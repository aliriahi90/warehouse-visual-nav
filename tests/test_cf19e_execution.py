import unittest
import numpy as np
from warehouse_nav.planning.astar import Grid
from warehouse_nav.counterfactual.execution_guard import (guard_action,admissible,grid_path_free,rolling_alignment,stop_paths)
from scripts.audit_cf19e_motion import motion_metrics
from warehouse_nav.counterfactual.depth_recovery import DepthRecovery,densify
from warehouse_nav.data.scenario_sampler import clear_line

class ExecutionTests(unittest.TestCase):
    def test_open_action_unchanged(self):
        g=Grid([]);a=[.5,.2]
        out,r=guard_action(g,[0,0,0],[1,0,.3,.1],a)
        np.testing.assert_allclose(out,a)
        self.assertFalse(r['intervened']);self.assertTrue(r['predicted_grid_clear'])
    def test_rolling_alignment_both_directions(self):
        for sign in (-1,1):
            out,r=guard_action(Grid([]),[0,0,0],[.4,sign*.5,0,0],[0,sign*.7])
            np.testing.assert_allclose(out,[.22,sign*.65])
            self.assertEqual(r['reason'],'rolling_alignment')
            self.assertTrue(r['intervened'])
    def test_corner_cut(self):
        g=Grid([]);g.blocked[g.cell([.3,.1])]=True
        self.assertFalse(grid_path_free(g,np.array([[.19,.19,0],[.21,.21,0]])))
    def test_braking_prediction_rejects_entry(self):
        g=Grid([]);g.blocked[g.cell([.5,.1])]=True
        pose=np.array([.15,.1,0.]);vel=[.4,0.]
        self.assertFalse(admissible(g,pose,vel,[.8,0]))
        out,r=guard_action(g,pose,[.2,.7,*vel],[.8,0])
        self.assertTrue(r['intervened'])
        self.assertTrue(r['predicted_grid_clear'])
        self.assertTrue(admissible(g,pose,vel,out))
    def test_no_route_stop(self):
        g=Grid([]);g.blocked[g.cell([0,0])]=True
        out,r=guard_action(g,[0,0,0],[1,0,.2,0],[.5,0],False)
        np.testing.assert_array_equal(out,[0,0]);self.assertEqual(r['reason'],'planner_stop')
        self.assertFalse(r['predicted_grid_clear'])
        self.assertTrue(g.blocked[g.cell([0,0])]) # no clearing the grid
    def test_metrics_distinguish_failed_pivot_and_arc(self):
        stationary=np.zeros((13,3))
        self.assertFalse(motion_metrics(stationary,[0,.65],0,12)['passed'])
        arc=np.linspace(np.zeros(3),[.18,.10,.5],13)
        self.assertTrue(motion_metrics(arc,[.22,.65],0,12)['passed'])
        self.assertFalse(motion_metrics(arc,[.22,-.65],0,12)['passed'])
        self.assertFalse(motion_metrics(arc,[.22,.65],101,12)['passed'])
        self.assertFalse(motion_metrics(arc[:10],[.22,.65],0,12)['passed'])
    def test_complete_stop_horizon(self):
        for path in stop_paths([0,0,0],[1.2,0],[1,0]):
            self.assertLess(abs(path[-1,0]-path[-2,0]),1e-7)

if __name__=='__main__':unittest.main()
