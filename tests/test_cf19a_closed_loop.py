import unittest
import numpy as np
from warehouse_nav.counterfactual.closed_loop_plan import scenes,make_plan
from warehouse_nav.counterfactual.geometry import signed_clearance
from warehouse_nav.counterfactual.closed_loop_policy import noise_for,METHODS
from scripts.evaluate_cf19a_closed_loop import summarize

class PlanTests(unittest.TestCase):
    def test_paired_missions(self):
        for cohort,seed in [('hard',81000),('shift',82000)]:
            plan=make_plan(cohort,6,seed)
            self.assertEqual(plan,make_plan(cohort,6,seed))
            ss=scenes(cohort)
            self.assertEqual(ss['clean'].planning(),ss['clutter'].planning())
            for m in plan['missions']:
                path=np.array(m['path'])
                self.assertGreaterEqual(signed_clearance(path,ss['clean'].actual()).min(),.12)
                self.assertLess(signed_clearance(path,[m['target_box']]).min(),-.15)
                self.assertLess(m['feasible_detour_length'],2*m['planned_length'])
                np.testing.assert_allclose(path[0],m['start'][:2])
                np.testing.assert_allclose(path[-1],m['goal'])
    def test_noise(self):
        a=noise_for(81000,0)
        self.assertEqual(a.shape,(1,16,10,2));np.testing.assert_array_equal(a,noise_for(81000,0))
        self.assertFalse(np.array_equal(a,noise_for(81000,1)))
        self.assertFalse(np.array_equal(a,noise_for(82000,0)))
    def test_summary(self):
        row=dict(method='paired_bridge',outcome='collision',final_distance_m=1.,goal_progress_m=4.,path_length_m=4.,sim_seconds=6.,
            path_efficiency=None,min_proxy_clearance_m=-.01,near_stop_fraction=.1,reverse_fraction=.01,p95_policy_ms=15.,repair_selected_fraction=.5)
        r=summarize([row,dict(row,outcome='success',path_efficiency=.9)])['paired_bridge']
        self.assertEqual(r['collision_rate'],.5);self.assertEqual(r['success_rate'],.5)
        self.assertEqual(r['mean_success_path_efficiency'],.9)

try:
    import torch
except ModuleNotFoundError:torch=None

@unittest.skipIf(torch is None,'PyTorch unavailable here')
class CandidateTests(unittest.TestCase):
    def test_all_methods(self):
        from warehouse_nav.counterfactual.closed_loop_policy import CandidatePolicy,REPAIR_METHODS
        from warehouse_nav.counterfactual.risk import RiskNet
        from warehouse_nav.counterfactual.repair_model import RepairNet
        class FakeFlow(torch.nn.Module):
            def context(self,rgb,depth,state):return state[:,None,:]
            def decode(self,c,x,t):return .4-x
        actor=CandidatePolicy(FakeFlow(),RiskNet(),{m:RepairNet() for m in REPAIR_METHODS},'cpu')
        rgb=np.zeros((64,64,3),np.uint8);dep=np.ones((64,64,1),np.float32)
        s=np.array([.8,0,.2,0],np.float32)
        for m in METHODS:
            a,diag=actor.choose(m,rgb,dep,s,81000,0)
            self.assertEqual(a.shape,(2,));self.assertTrue(np.isfinite(a).all())
            self.assertLessEqual(np.abs(a).max(),1.);self.assertTrue(0<=diag['index']<16)
if __name__=='__main__':unittest.main()
