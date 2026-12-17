import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from warehouse_nav.rl.ppo13_common import (VERSION,MODES,sha256,atomic_json,read_json,checkpoint_steps,
    validate_disjoint,stats_for_train,normalize_features)
from scripts.summarize_ppo13 import normalized_auc,analyze
from scripts import run_ppo13_benchmark as runner


def report(seed,mode,t,success=True,settings=None):
    return dict(policy_settings=settings or dict(train_seed=seed,mode=mode,actual_steps=t),
        scenario_hash="fixture",requested_episodes=2,
        episodes=[dict(seed=59000+i,scenario="straight",requested_start=[0,0,0],start=[0,0,0],goal=[1,0],
            planned_length=1.,outcome="success" if success else "timeout",steps=10,sim_seconds=1.,
            path_length=1. if success else .1,final_distance=0. if success else .9,p95_inference_ms=10.) for i in range(2)])


class TestPhase13(unittest.TestCase):
    def test_checkpoint_schedule(self):
        self.assertEqual(checkpoint_steps(1024,256,128),[0,256,512,768,1024])
        self.assertEqual(checkpoint_steps(1024,768,128),[0,768,1024])
        with self.assertRaises(ValueError):checkpoint_steps(513,256,128)
        with self.assertRaises(ValueError):validate_disjoint(58000,100,58099,3)
        validate_disjoint(58000,100,58100,3)

    def test_normalization(self):
        x=np.array([[1,0],[1,2]],np.float32);mean,scale=stats_for_train(x)
        np.testing.assert_allclose(normalize_features(x,mean,scale),[[0,-1],[0,1]])
        np.testing.assert_allclose(normalize_features([100,1],mean,scale),[10,0])
        with self.assertRaises(ValueError):normalize_features([np.nan,0],mean,scale)

    def test_curves(self):
        self.assertAlmostEqual(normalized_auc([0,100,200],[0,.5,1]),.5)
        reports=[report(42,"scratch",0,False),report(42,"warm",0),
                 report(42,"scratch",100,False),report(42,"warm",100),report(42,"residual",100)]
        r=analyze(reports)
        self.assertEqual(r["summary"]["warm"]["mean_success"],[1.,1.])
        self.assertEqual(r["mean_warm_minus_scratch_auc"],1.)
        self.assertEqual(r["per_seed"]["42"]["residual"]["points"][0]["source"],"warm0")
        self.assertIsNone(r["summary"]["warm"]["std_success"])
        reports[-1]["scenario_hash"]="wrong"
        with self.assertRaises(ValueError):analyze(reports)

    def test_runner(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);enc=root/"encoder.pt";enc.write_bytes(b"encoder")
            actor=root/"actor_s42.pt";actor.write_bytes(b"actor");cfg=root/"config.yaml";cfg.write_text("foo: 1")
            out=root/"out";calls=[]
            args=["--encoder",str(enc),"--actor-dir",str(root),"--config",str(cfg),
                "--output-dir",str(out),"--steps","256","--checkpoint-every","128","--n-steps","128",
                "--batch","64","--episodes","2"]
            def child(cmd,check=True):
                calls.append(cmd)
                def v(k):return cmd[cmd.index(k)+1]
                if "scripts.train_ppo13" in cmd:
                    job=Path(v("--output-dir"));job.mkdir();mode=v("--mode")
                    common=dict(scenario_pool=[],scene={},config_sha256=sha256(cfg),clearance_weight=.05,smoothness_weight=.01,
                        learning_rate=.0003,gamma=.99,gae_lambda=.95,arch=[128,128],log_std_init=-1.5,n_epochs=10)
                    atomic_json(job/"training_plan.json",common)
                    rows=[]
                    for t in [0,128,256]:
                        ck=job/f"step_{t:08d}.zip";ck.write_bytes(f"{mode}-{t}".encode());h=sha256(ck)
                        atomic_json(ck.with_suffix(".meta.json"),dict(common,actual_steps=t,seed=42,mode=mode,
                            encoder_sha256=sha256(enc),actor_init_sha256=sha256(actor),checkpoint_sha256=h,
                            scenario_seed=58000,scenario_count=100,max_steps=1200,scale=.2,n_steps=128,batch=64))
                        rows.append(dict(step=t,sha256=h))
                    atomic_json(job/"complete.json",dict(actual_steps=256,records=rows))
                elif "scripts.evaluate_diverse" in cmd:
                    ck=Path(v("--ppo-checkpoint"));m=read_json(ck.with_suffix(".meta.json"))
                    settings=dict(mode=m["mode"],actual_steps=m["actual_steps"],train_seed=42,checkpoint_sha256=sha256(ck),
                        encoder_sha256=sha256(enc),actor_init_sha256=sha256(actor))
                    atomic_json(v("--output"),report(42,m["mode"],m["actual_steps"],settings=settings))
                else:assert "scripts.summarize_ppo13" in cmd
            with patch.object(runner.subprocess,"run",child):
                runner.main(args);self.assertEqual(len(calls),12) # 3 training, 8 evaluations, 1 summary
                calls.clear();runner.main(args+["--resume"]);self.assertEqual(len(calls),1)
                with self.assertRaises(ValueError):runner.main(args+["--resume","--batch","32"])

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("torch","gymnasium","stable_baselines3")),"torch/SB3 unavailable")
    def test_actor_transfer_and_ppo_updates(self):
        import torch
        import gymnasium as gym
        from stable_baselines3 import PPO
        from warehouse_nav.rl.ppo13 import Actor,actor_state,assign_actor
        from warehouse_nav.rl.common import compose_action
        class Toy(gym.Env):
            action_space=gym.spaces.Box(-1,1,(2,),np.float32)
            observation_space=gym.spaces.Box(-10,10,(6,),np.float32)
            def reset(self,seed=None,options=None):
                super().reset(seed=seed);self.n=0;return np.ones(6,np.float32),{}
            def step(self,a):
                self.n+=1;return np.ones(6,np.float32),-float(np.square(a-.3).sum()),False,self.n==5,{}
        torch.manual_seed(42);actor=Actor(6)
        with torch.no_grad():actor.output.bias.copy_(torch.tensor([.2,-.3]))
        x=np.linspace(-1,1,6,dtype=np.float32)
        expected=actor.clipped(x)
        critics=[]
        for mode in MODES:
            model=PPO("MlpPolicy",Toy(),seed=42,device="cpu",n_steps=8,batch_size=4,n_epochs=1,
                policy_kwargs=dict(net_arch=dict(pi=[128,128],vf=[128,128]),log_std_init=-1.5))
            before={k:v.clone() for k,v in model.policy.value_net.state_dict().items()}
            assign_actor(model.policy,actor_state(actor),mode,6)
            for k,v in model.policy.value_net.state_dict().items():torch.testing.assert_close(v,before[k])
            critics.append(before)
            a,_=model.predict(x,deterministic=True)
            if mode=="residual":
                np.testing.assert_allclose(a,[0,0],atol=1e-6)
                np.testing.assert_allclose(compose_action(expected,a,"residual",.2),expected)
            else:np.testing.assert_allclose(a,expected,atol=1e-6)
            model.learn(8,reset_num_timesteps=False);model.learn(8,reset_num_timesteps=False)
            self.assertEqual(model.num_timesteps,16)
        for k in critics[0]:
            for critic in critics[1:]:torch.testing.assert_close(critic[k],critics[0][k])

if __name__=="__main__":unittest.main()
