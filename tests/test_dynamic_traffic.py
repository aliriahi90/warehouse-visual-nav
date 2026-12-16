import unittest,json
import numpy as np
from warehouse_nav.simulation.dynamic_traffic import make_scenario,make_suite,Track,TRAFFIC_TYPES
from warehouse_nav.planning.dynamic_guard import constant_velocity_ttc,clearance,predicted_clearance,predictive_feasible
from scripts.compare_traffic import compare_traffic

class TrafficTests(unittest.TestCase):
    def test_schedule_reproducibility(self):
        a=make_suite(41000,6);b=make_suite(41000,6)
        self.assertEqual([s.metadata() for s in a],[s.metadata() for s in b])
        self.assertEqual({k:sum(s.name==k for s in a) for k in TRAFFIC_TYPES},{k:2 for k in TRAFFIC_TYPES})
        self.assertNotEqual([s.metadata() for s in a],[s.metadata() for s in make_suite(41001,6)])
    def test_routes_clear(self):
        for seed in range(30):
            for name in TRAFFIC_TYPES:
                s=make_scenario(seed,name)
                np.testing.assert_allclose(s.path()[0],s.start)
                np.testing.assert_allclose(s.path()[-1],s.goal)
                self.assertGreater(s.length,5)
    def test_track_motion(self):
        t=Track((0,0),(2,0),1,1)
        np.testing.assert_allclose(t.position(.5),[0,0])
        np.testing.assert_allclose(t.position(2.5),[1.5,0])
        np.testing.assert_allclose(t.position(50),[2,0])
        with self.assertRaises(ValueError):Track((0,0),(0,0),1,0)
    def test_ttc(self):
        self.assertGreater(constant_velocity_ttc([0,0,0],[1,0],[3,0],[-1,0]),0)
        self.assertIsNone(constant_velocity_ttc([0,0,0],[1,0],[3,0],[2,0]))
        self.assertEqual(constant_velocity_ttc([0,0,0],[0,0],[.1,0],[0,0]),0)
        self.assertIsNone(constant_velocity_ttc([0,0,0],[1,0],[3,3],[-1,0]))
    def test_predictive_guard(self):
        scan=np.full(360,12.)
        pose=np.array([0.,0.,0.]);vel=[0.,0.];cmd=np.array([.5,0.])
        # The moving actor crosses the commanded path, despite being far enough now.
        self.assertFalse(predictive_feasible(cmd,scan,pose,vel,[.75,1.5],[0.,-1.25]))
        self.assertTrue(predictive_feasible(cmd,scan,pose,vel,[.75,1.5],[0.,1.25]))
        self.assertTrue(predictive_feasible(cmd,scan,pose,vel,[4.,4.],[0.,0.]))
        self.assertFalse(predictive_feasible([np.nan,0],scan,pose,vel,[4.,4.],[0.,0.]))
    def test_world_rotation(self):
        a=predicted_clearance([.5,.2],[0,0,0],[.1,0],[1.2,1.4],[0,-.5])
        b=predicted_clearance([.5,.2],[0,0,np.pi/2],[.1,0],[-1.4,1.2],[.5,0])
        self.assertAlmostEqual(a,b,places=10)
    def test_compare(self):
        s=make_scenario(1,"crossing");f=json.loads(json.dumps(s.metadata()))
        row=dict(seed=1,scenario=s.name,fixture=f,requested_start=[*s.start,s.yaw],start=[*s.start,s.yaw],
                 goal=list(s.goal),planned_length=s.length,path_length=s.length,final_distance=.1,outcome="success",
                 steps=1,sim_seconds=.1,p95_inference_ms=10.,trajectory=[[0,0,0],[.1,0,0]],commands=[[.1,0]],
                 actor_trajectory=[[2,0],[2,0]],actor_velocities=[[0,0],[0,0]],traffic_clearance_m=[1.,.9],
                 ttc_s=[None,None],ttc_warning_steps=0,max_actor_tracking_error_m=.01,near_miss=False,
                 disc_overlap=False,min_traffic_clearance_m=.9,controller_sources=["learned"],
                 snapshot_unsafe=[False],predictive_unsafe=[False],intervention_reasons=["none"])
        raw=dict(policy="dynamic-traffic",mode="raw",requested_episodes=1,scenario_hash="fixture",
                 manifest={"fixtures":[f]},settings={"prediction_horizon":1.5,"gate":{"threshold":.1}},episodes=[row])
        pred=dict(raw,mode="predictive")
        r=compare_traffic([("raw",raw),("pred",pred)])
        self.assertEqual(r["runs"]["raw"]["traffic"]["learned_fraction"],1)
        with self.assertRaises(ValueError):compare_traffic([("raw",raw),("pred",dict(pred,scenario_hash="other"))])

if __name__=="__main__":unittest.main()
