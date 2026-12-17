"""Phase 12 regression tests. GPU/Isaac rollouts remain a separate smoke gate."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import importlib.util
import numpy as np

from warehouse_nav.data.temporal import ActionChunk, ObservationHistory, history_indices, read_history
from scripts import run_temporal_ablation as runner

class TestTemporal(unittest.TestCase):
    def test_causal_indices(self):
        np.testing.assert_array_equal(history_indices(0,4,2),[0,0,0,0])
        np.testing.assert_array_equal(history_indices(3,4,2),[0,0,1,3])
        np.testing.assert_array_equal(history_indices(12,4,2),[6,8,10,12])
        np.testing.assert_array_equal(history_indices(3,4,2,"repeat"),[3,3,3,3])

    def test_online_offline_equivalence(self):
        stream=np.arange(40).reshape(20,2)
        for mode in ("past","repeat"):
            history=ObservationHistory(4,2,mode)
            for t,obs in enumerate(stream):
                history.append(obs,obs+1,obs+2)
                online=history.inputs()
                idx=history_indices(t,4,2,mode)
                for j in range(3):np.testing.assert_array_equal(online[j],read_history(stream+j,idx))
            history.reset()
            with self.assertRaises(RuntimeError):history.inputs()
            history.append([99],[100],[101])
            np.testing.assert_array_equal(history.inputs()[0],[[99]]*4)

    def test_history_owns_memory(self):
        h=ObservationHistory(2)
        x=np.array([1])
        h.append(x,x,x);x[0]=4;h.append(x,x,x)
        np.testing.assert_array_equal(h.inputs()[0],[[1],[4]])

    def test_chunks(self):
        c=ActionChunk(3,10);p=np.arange(20).reshape(10,2)/20
        self.assertTrue(c.needs_plan);c.load(p)
        with self.assertRaises(RuntimeError):c.load(p)
        np.testing.assert_allclose([c.pop() for _ in range(3)],p[:3])
        self.assertTrue(c.needs_plan);c.load(p)
        self.assertEqual(c.plan_calls,2)
        c.reset();self.assertTrue(c.needs_plan);self.assertEqual(c.plan_calls,0)
        with self.assertRaises(ValueError):c.load(p[:2])
        p[0,0]=np.nan
        with self.assertRaises(ValueError):c.load(p)
        with self.assertRaises(ValueError):ActionChunk(11,10)

    def test_full_orchestration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/"data.h5";data.write_bytes(b"synthetic")
            config=root/"config.yaml";config.write_text("synthetic")
            out=root/"out";calls=[]
            args=["--data",str(data),"--config",str(config),"--output-dir",str(out),"--epochs","1","--episodes","2"]
            def child(cmd,check=True):
                calls.append(cmd)
                def v(key,default=None):return cmd[cmd.index(key)+1] if key in cmd else default
                dest=Path(v("--output"))
                if "scripts.train_bc" in cmd:
                    dest.write_bytes(b"fake checkpoint")
                    meta=dict(seed=int(v("--seed")),split_seed=int(v("--split-seed")),sampling=v("--sampling"),
                        history=int(v("--history")),history_stride=int(v("--history-stride")),history_mode=v("--history-mode"),
                        samples_per_epoch=int(v("--samples-per-epoch")),train_episodes=["a"],val_episodes=["b"],
                        train_windows=100,val_windows=20,validation_samples=20)
                    dest.with_suffix(".metrics.json").write_text(json.dumps(dict(metadata=meta,history=[{}])))
                elif "scripts.evaluate_diverse" in cmd:
                    ck=Path(v("--checkpoint"));meta=json.loads(ck.with_suffix(".metrics.json").read_text())["metadata"]
                    ep=int(v("--episodes"));seed=int(v("--seed"))
                    settings={k:meta[k] for k in ("history","history_stride","history_mode")}
                    settings.update(prediction_horizon=10,execute_steps=int(v("--execute-steps")),checkpoint_sha256=runner.digest(ck))
                    dest.write_text(json.dumps(dict(requested_episodes=ep,seed=seed,action_samples=int(v("--action-samples")),policy_settings=settings,
                        episodes=[dict(seed=seed+i,outcome="success") for i in range(ep)])))
                else:dest.write_text("{}")
            with patch.object(runner.subprocess,"run",child):
                runner.main(args)
                self.assertEqual(len(calls),9) # 3 train + 5 eval + 1 compare
                calls.clear();runner.main(args+["--resume"])
                self.assertEqual(len(calls),1)
                with self.assertRaises(ValueError):runner.main(args+["--resume","--history","5"])

    @unittest.skipUnless(importlib.util.find_spec("torch"),"torch unavailable")
    def test_model_and_gradient(self):
        import torch
        from warehouse_nav.models.policy import Policy
        torch.manual_seed(2)
        for head in ("deterministic","cvae","flow"):
            p=Policy("cnn",head,3,d=32,history=2,history_stride=2)
            rgb=torch.randint(0,256,(1,2,32,32,3),dtype=torch.uint8)
            dep=torch.rand(1,2,32,32,1)*20;state=torch.rand(1,2,4);a=torch.zeros(1,3,2)
            loss=p.loss(rgb,dep,state,a);self.assertTrue(torch.isfinite(loss));loss.backward()
            self.assertIsNotNone(p.history_pos.grad)
            with torch.inference_mode():
                p.eval();y=p.sample(rgb,dep,state,steps=2)
                self.assertEqual(tuple(y.shape),(1,3,2));self.assertTrue(torch.isfinite(y).all())
                with self.assertRaises(ValueError):p.context(rgb[:,0],dep[:,0],state[:,0])

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("h5py"),"torch/h5py unavailable")
    def test_dataset_alignment(self):
        import h5py
        from warehouse_nav.data.sequences import Sequences
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"sample.h5"
            with h5py.File(f,"w") as h:
                for ep in range(3):
                    g=h.create_group(f"episode_{ep}");g.attrs["outcome"]="success"
                    x=np.arange(12)+ep*20
                    g["rgb"]=np.broadcast_to(x[:,None,None,None],(12,2,2,3)).astype(np.uint8)
                    g["depth"]=np.broadcast_to(x[:,None,None,None],(12,2,2,1)).astype(np.float16)
                    g["state"]=np.broadcast_to(x[:,None],(12,4)).astype(np.float32)
                    g["action"]=np.broadcast_to(x[:,None],(12,2)).astype(np.float32)
                    g["time"]=np.arange(12)*.1
            single=Sequences(f,"train",3);past=Sequences(f,"train",3,history=4,history_stride=2)
            repeat=Sequences(f,"train",3,history=4,history_stride=2,history_mode="repeat")
            self.assertEqual(single.index,past.index);self.assertEqual(single.index,repeat.index)
            for i,(_,key,t) in enumerate(past.index):
                ep=int(key.split("_")[-1]);ids=history_indices(t,4,2)+ep*20
                rgb,dep,state,a=past[i]
                np.testing.assert_array_equal(rgb[:,0,0,0],ids)
                np.testing.assert_array_equal(state[:,0],ids)
                np.testing.assert_array_equal(a,single[i][-1])
                np.testing.assert_array_equal(repeat[i][0][:,0,0,0],[ep*20+t]*4)

if __name__=="__main__":unittest.main()
