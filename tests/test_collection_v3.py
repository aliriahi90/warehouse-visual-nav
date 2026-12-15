"""Fast simulation-independent regression tests."""
import unittest
from collections import Counter
from types import SimpleNamespace
import numpy as np
from warehouse_nav.data.scenario_sampler import schedule,ScenarioSampler,clear_line
from warehouse_nav.data.diversity_sampler import sampling_probabilities
from warehouse_nav.data.trajectory_quality import QualityConfig,StagnationDetector
from warehouse_nav.data.perturbations import PerturbationConfig,PerturbationInjector
from warehouse_nav.data.windows import window_pool,episode_split
from warehouse_nav.data.collection_v3 import rollout
from warehouse_nav.data.v3_config import read_config
from warehouse_nav.planning.astar import Grid
from warehouse_nav.planning.recovery import feasible,RecoveringExpert

class Group(dict):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.attrs={"outcome":"success"}

class File(dict): pass

class V3Tests(unittest.TestCase):
    def test_quota(self):
        p=dict(straight_navigation=.25,intersection_turns=.30,long_complex_routes=.20,heading_recovery=.25)
        s=schedule(p,20,300)
        self.assertEqual(Counter(s),dict(straight_navigation=5,intersection_turns=6,long_complex_routes=4,heading_recovery=5))
        self.assertEqual(s,schedule(p,20,300))
    def test_scenarios(self):
        obstacles=[(x,y,8,1.2) for x in (-5.5,5.5) for y in (-6.9,-3.2,.5,4.2)]
        obstacles += [(0,10,30,.2),(0,-10,30,.2),(15,0,.2,20),(-15,0,.2,20)]
        grid=Grid(obstacles,inflation=.6)
        for i,name in enumerate(("straight_navigation","intersection_turns","long_complex_routes","heading_recovery")):
            s=ScenarioSampler(grid,300+i).sample(name)
            self.assertTrue(np.linalg.norm(s.goal-s.start)>=5)
            self.assertTrue(all(clear_line(grid,a,b) for a,b in zip(s.path[:-1],s.path[1:])))
            if name=="straight_navigation":self.assertAlmostEqual(s.turn_complexity,0.)
            if name=="long_complex_routes":self.assertGreaterEqual(s.path_length,15.)
    def test_stagnation(self):
        m=StagnationDetector(QualityConfig(window_seconds=1))
        for _ in range(10):r=m.update([0,0,0],[.025,.08])
        self.assertTrue(r["stagnant"])
        m.reset()
        for i in range(10):r=m.update([0,0,i*.08],[0,.6])
        self.assertFalse(r["stagnant"])
    def test_recovery_bound(self):
        e=RecoveringExpert([[-1,0],[2,0]],Grid([]),[2,0],max_attempts=2)
        self.assertTrue(e.recover(np.array([-1.,0,0])))
        self.assertTrue(e.recover(np.array([-1.,0,0])))
        self.assertFalse(e.recover(np.array([-1.,0,0])))
        self.assertFalse(feasible([.5,0],np.full(360,.1)))
        self.assertTrue(feasible([.5,0],np.full(360,12.)))
    def test_perturbation(self):
        i=PerturbationInjector(PerturbationConfig(probability_per_episode=1,duration_steps=5),12)
        label=np.array([.4,0],np.float32);original=label.copy()
        events=[]
        for step in range(200):
            a,event=i.apply(label,step,np.full(360,12.),[0,0]);events.append(event)
            self.assertTrue((np.abs(a)<=1).all())
        self.assertEqual(events.count("perturbation"),5)
        self.assertEqual(events.count("recovery"),20)
        np.testing.assert_array_equal(label,original)
    def test_windows(self):
        a=np.zeros((8,2));executed=a.copy();executed[3,1]=.4
        g=Group(action=a,executed_action=executed,valid_label=np.array([1,1,1,1,1,0,1,1]),sampling_priority=np.arange(8))
        i,w=window_pool(g,3);np.testing.assert_array_equal(i,[0]);self.assertEqual(len(i),len(w))
        i,w=window_pool(g,1);np.testing.assert_array_equal(i,[0,1,2,3,4,6,7])
        g.attrs["outcome"]="timeout";self.assertEqual(len(window_pool(g,1)[0]),0)
    def test_split_and_priority(self):
        f=File({f"episode_{i}":Group() for i in range(10)})
        tr,va=episode_split(f);self.assertEqual(len(va),2);self.assertFalse(set(tr)&set(va))
        p=sampling_probabilities([0,0,1],rho=.7);self.assertAlmostEqual(p.sum(),1.);self.assertGreater(p[2],p[0]);self.assertGreater(p[0],0.)
    def test_rollout_stalled(self):
        class Env:
            obstacles=[]
            def reset(self,seed,options):
                self.p=np.array(options["start"]);self.rgb=np.zeros((4,4,3),np.uint8);self.depth=np.ones((4,4,1),np.float32);return self.obs(),{}
            def obs(self):return dict(rgb=self.rgb,depth=self.depth,state=np.zeros(4,np.float32))
            def pose(self):return self.p.copy()
            def step(self,a):
                self.rgb[:]+=1
                return self.obs(),0.,False,False,dict(pose=self.pose(),lidar=np.full(360,12.),collision=False,contact_force=0.)
        cfg=read_config("configs/collection_v3.yaml");cfg["max_steps"]=100;cfg["stagnation"].update(window_seconds=.3,max_recovery_attempts=1);cfg["perturbations"]["enabled"]=False
        s=SimpleNamespace(start=np.array([-1.,0]),goal=np.array([3.,0]),yaw=0.,path=np.array([[-1.,0],[3.,0]]))
        rows=[];result=rollout(Env(),s,1,cfg,lambda p,o:np.full(360,12.),rows.append)
        self.assertEqual(result["outcome"],"stagnation");self.assertEqual(result["recovery_attempts"],1)
        self.assertTrue(rows[-1]["truncated"]);self.assertFalse(rows[-1]["valid_label"])
        self.assertEqual(rows[0]["rgb"].max(),0)
    def test_writer(self):
        try:import h5py
        except ImportError:self.skipTest("h5py unavailable")
        import tempfile
        from pathlib import Path
        from warehouse_nav.data.v3_writer import BufferedWriter
        with tempfile.TemporaryDirectory() as d,h5py.File(Path(d)/"test.h5","w") as f:
            w=BufferedWriter(f.create_group("episode_0"),batch=2)
            for i in range(3):w.append(dict(action=np.array([i,i],np.float32),event_type=np.bytes_("normal")))
            w.flush();self.assertEqual(f["episode_0/action"].shape,(3,2))
            self.assertEqual(f["episode_0/event_type"][-1],b"normal")
if __name__=="__main__":unittest.main()
