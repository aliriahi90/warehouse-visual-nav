import unittest
import numpy as np
from warehouse_nav.counterfactual.geometry import candidate_library,labels,pose_state
from warehouse_nav.counterfactual.flow_rerank import progress_for_actions,first_action_medoid,rank_index,oracle_index

class FlowRerankTests(unittest.TestCase):
    def test_local_world_progress_agree(self):
        pose=np.array([5.,-3.,1.2]);velocity=np.array([.6,.1]);goal=np.array([5.8,-1.8])
        actions=candidate_library()
        p=progress_for_actions(pose_state(pose,velocity,goal),actions)
        np.testing.assert_allclose(p,labels(pose,velocity,goal,actions,[])['progress'],atol=1e-5)
    def test_selection(self):
        p=[1.,.9,.2];r=[.9,.05,.2]
        self.assertEqual(rank_index(p,r),1)
        self.assertEqual(rank_index(p,r,0.),0)
        self.assertEqual(oracle_index(p,[1,0,0],[1,0,1]),2)
        self.assertIsNone(oracle_index(p,[1,1,0],[1,1,0]))
        with self.assertRaises(ValueError):rank_index(p,[1.,np.nan,0.])
    def test_medoid(self):
        a=np.repeat(np.array([[[.1,0.]],[[.4,0.]],[[1.,0.]]]),10,axis=1)
        self.assertEqual(first_action_medoid(a),1)
    def test_summary_oracle_coverage(self):
        from scripts.evaluate_cf18_flow_candidates import summarize_rows, METHODS
        rows=[dict(seed=1,risk=[1,0],certain=[1,1],progress=[.9,.7],reverse_fraction=0.,
                   predicted_risk={k:[.8,.1] for k in METHODS},
                   selection=dict(flow_first=0,oracle_if_feasible=1)),
              dict(seed=2,risk=[1,1],certain=[1,1],progress=[.4,.3],reverse_fraction=.25,
                   predicted_risk={k:[.8,.9] for k in METHODS},
                   selection=dict(flow_first=0,oracle_if_feasible=None))]
        s=summarize_rows(rows,['flow_first','oracle_if_feasible'])
        self.assertEqual(s['feasible_candidate_coverage'],.5)
        self.assertEqual(s['methods']['oracle_if_feasible']['coverage'],.5)
        self.assertEqual(s['methods']['flow_first']['analytic_risk'],1.)
if __name__=='__main__':unittest.main()
