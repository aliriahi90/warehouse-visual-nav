import unittest
from types import SimpleNamespace
import numpy as np
from warehouse_nav.data.dagger import mix_command,dagger_rollout,mixed_probabilities
from warehouse_nav.data.windows import window_pool
from warehouse_nav.data.v3_config import read_config
from scripts.compare_navigation import compare,wilson

class Group(dict):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.attrs={"outcome":"stagnation","collection_method":"dagger"}

class TestDagger(unittest.TestCase):
    def test_beta(self):
        rng=np.random.default_rng(3);scan=np.full(360,12.);teacher=np.array([.1,0]);student=np.array([.4,0])
        a,src=mix_command(student,teacher,True,scan,[0,0],rng,0,False)
        self.assertEqual(src,"student");np.testing.assert_allclose(a,student)
        a,src=mix_command(student,teacher,True,scan,[0,0],rng,1,False)
        self.assertEqual(src,"expert");np.testing.assert_allclose(a,teacher)
    def test_guard(self):
        a,src=mix_command([.5,0],[0,0],False,np.full(360,.1),[0,0],np.random.default_rng(0),0,True)
        self.assertEqual(src,"shield_stop");np.testing.assert_array_equal(a,[0,0])
    def test_windows(self):
        g=Group(action=np.zeros((4,2)),executed_action=np.ones((4,2)),valid_label=[True,False,True,True],sampling_priority=[1,0,2,3])
        np.testing.assert_array_equal(window_pool(g,1)[0],[0,2,3])
        self.assertEqual(len(window_pool(g,2)[0]),0)
    def test_failed_learner_labels_preserved(self):
        class Env:
            obstacles=[]
            def reset(self,seed,options):
                self.p=np.array(options["start"]);self.rgb=np.zeros((4,4,3),np.uint8);self.depth=np.ones((4,4,1),np.float32);return self.obs(),{}
            def obs(self):return dict(rgb=self.rgb,depth=self.depth,state=np.zeros(4,np.float32))
            def pose(self):return self.p.copy()
            def step(self,a):
                self.rgb[:]+=1
                return self.obs(),0.,False,False,dict(pose=self.pose(),lidar=np.full(360,12.),collision=False,contact_force=0.)
        cfg=read_config("configs/collection_v3.yaml");cfg["max_steps"]=10;cfg["stagnation"]["window_seconds"]=.3
        scenario=SimpleNamespace(start=np.array([-1.,0]),goal=np.array([3.,0]),yaw=0.,path=np.array([[-1.,0],[3.,0]]))
        rows=[]
        res=dagger_rollout(Env(),scenario,2000,cfg,lambda p,o:np.full(360,12.),lambda *x:np.zeros(2),rows.append,beta=0)
        self.assertEqual(res["outcome"],"stagnation");self.assertTrue(rows[-1]["truncated"])
        self.assertTrue(rows[-1]["valid_label"]);self.assertGreater(rows[0]["action"][0],0)
        np.testing.assert_array_equal(rows[0]["executed_action"],[0,0])
        self.assertEqual(rows[0]["rgb"].max(),0)
    def test_mixed_sampling(self):
        p=mixed_probabilities([0,1,2],[0,1],.3,.7,1.)
        self.assertAlmostEqual(p.sum(),1.)
        self.assertAlmostEqual(p[:3].sum(),.7)
        self.assertAlmostEqual(p[3:].sum(),.3)
    def test_dataset_aggregation(self):
        try:import h5py,torch
        except ImportError:self.skipTest("h5py or torch unavailable")
        import tempfile
        from pathlib import Path
        from warehouse_nav.data.dagger_dataset import DaggerSequences
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)/"expert.h5";extra=Path(d)/"dagger.h5"
            with h5py.File(base,"w") as f:f.create_group("episode_000000300").attrs["seed"]=300
            with h5py.File(extra,"w") as f:
                f.attrs["schema"]="warehouse-dagger-v1"
                g=f.create_group("episode_000002000");g.attrs.update(seed=2000,outcome="stagnation",collection_method="dagger")
                for k,v in dict(action=np.zeros((3,2),np.float32),rgb=np.zeros((3,4,4,3),np.uint8),depth=np.zeros((3,4,4,1),np.float16),state=np.zeros((3,4),np.float32),valid_label=[True,False,True],sampling_priority=[.1,0,.3]).items():g.create_dataset(k,data=v)
            data=DaggerSequences([extra],base);self.assertEqual(len(data),2)
            self.assertEqual(tuple(data[0][-1].shape),(1,2))
            with self.assertRaises(ValueError):DaggerSequences([extra,extra],base)
    def test_state_only(self):
        try:import torch
        except ImportError:self.skipTest("torch unavailable")
        from warehouse_nav.models.policy import Policy
        m=Policy(backbone="state",head="deterministic",horizon=1).eval()
        state=torch.tensor([[1.,0.,.2,0.]])
        with torch.no_grad():
            a=m.sample(torch.zeros(1,224,224,3),torch.zeros(1,224,224,1),state)
            b=m.sample(torch.rand(1,224,224,3),torch.rand(1,224,224,1),state)
        self.assertEqual(tuple(a.shape),(1,1,2));torch.testing.assert_close(a,b)
    def test_comparison(self):
        def row(k,success):
            return dict(seed=k,scenario="straight",goal=[1,2],start=[0,0,0],planned_length=2.,
                        path_length=2.,outcome="success" if success else "timeout",sim_seconds=4.,final_distance=0.,p95_inference_ms=10.)
        a=dict(requested_episodes=2,scenario_hash="x",episodes=[row(1,True),row(2,False)])
        b=dict(requested_episodes=2,scenario_hash="x",episodes=[row(1,True),row(2,True)])
        r=compare([("a",a),("b",b)])
        self.assertEqual(r["paired_vs_baseline"]["b"]["improved_episodes"],1)
        self.assertAlmostEqual(r["runs"]["b"]["success_rate"],1)
        self.assertLess(wilson(20,20)[0],1)
        b["episodes"][0]["goal"]=[2,2]
        with self.assertRaises(ValueError):compare([("a",a),("b",b)])
if __name__=="__main__":unittest.main()
