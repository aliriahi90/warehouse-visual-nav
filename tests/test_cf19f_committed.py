import unittest
import numpy as np
from warehouse_nav.planning.astar import Grid
from warehouse_nav.counterfactual.committed_recovery import (CommittedRecovery,centered_target,local_search,rollout_bank)
from warehouse_nav.counterfactual.execution_guard import admissible,grid_path_free
from warehouse_nav.counterfactual.geometry import integrate,SCALE
from warehouse_nav.counterfactual.depth_recovery import DepthRecovery,densify

class CommitTests(unittest.TestCase):
    def test_batched_model_matches_existing_integrator(self):
        a=np.array([[.22,.65],[.32,0],[0.,-.65]])
        p=np.array([1,2,.3]);v=np.array([.1,.2]);paths=rollout_bank(p,v,a)
        for k in range(2):
            for i,x in enumerate(a):
                seq=np.vstack([np.tile(x,(3,1)),np.zeros((16,2))])
                np.testing.assert_allclose(integrate(p,v if not k else x*SCALE,seq),paths[k,i],atol=1e-12)

    def test_commit_trigger_and_release(self):
        c=CommittedRecovery();p=np.array([0.,0.,0.])
        for i,r in enumerate(['rolling_alignment','accepted','tracker_fallback','scaled_proposal']):
            self.assertFalse(c.observe(r,p,i))
        self.assertTrue(c.observe('brake_no_admissible_action',p,4));self.assertEqual(c.activations,1)
        self.assertTrue(c.maybe_release([.5,0.,0.],[1.,0.],5,True)) # min duration
        self.assertTrue(c.maybe_release([.2,0.,0.],[1.,0.],15,True)) # min motion
        self.assertTrue(c.maybe_release([.5,0.,np.pi/2],[1.,0.],15,True)) # heading
        self.assertTrue(c.maybe_release([.5,0.,0.],[1.,0.],15,False)) # valid route
        self.assertFalse(c.maybe_release([.5,0.,0.],[1.,0.],15,True))

    def test_normal_motion_not_overridden(self):
        c=CommittedRecovery()
        for i in range(20):self.assertFalse(c.observe('rolling_alignment' if i%2 else 'accepted',[0,0,0],i))
        self.assertEqual(c.activations,0)

    def test_cell_center_and_pivot_at_boundary(self):
        g=Grid([]);g.blocked[:75,:]=True
        p=np.array([.001,.05,-1.70]);tail=np.array([p[:2],[.05,-.12],[.1,-.3],[.1,-.5]])
        target=centered_target(g,p,tail,tail[-1])
        self.assertGreater(target[0],.09)
        a,d=local_search(g,p,[0.,0.],target)
        np.testing.assert_allclose(a,[0.,.65])
        self.assertTrue(d['predicted_grid_clear']);self.assertTrue(admissible(g,p,[0,0],a))

    def test_no_route_stop_does_not_clear_map(self):
        c=CommittedRecovery();r=DepthRecovery([],np.array([[0.,0.],[1.,0.]]),[1.,0.])
        r.grid.blocked[r.grid.cell([0,0])]=True
        a,d=c.command(r,[0.,0.,0.],[0.,0.],[1.,0.],False)
        np.testing.assert_equal(a,[0.,0.]);self.assertEqual(d['reason'],'planner_stop')
        self.assertTrue(r.grid.blocked[r.grid.cell([0,0])]);self.assertFalse(d['predicted_grid_clear'])

    def test_ideal_local_motion_at_grid_boundary(self):
        p=np.array([.001,.05,-1.70]);goal=np.array([.3,-1.0]);v=np.zeros(2)
        r=DepthRecovery([],densify(np.array([p[:2],[.1,-.3],goal])),goal);r.grid.blocked[:75,:]=True
        start_dist=np.linalg.norm(goal-p[:2])
        for i in range(80):
            wp,rec=r.update(p,i)
            a,d=CommittedRecovery().command(r,p,v,wp,rec['mode']!='no_route')
            new=integrate(p,v,np.array([a]))
            self.assertTrue(grid_path_free(r.grid,new))
            p=new[-1];v+=np.clip(a*SCALE-v,-np.array([.8,3.])*.1,np.array([.8,3.])*.1)
            if np.linalg.norm(goal-p[:2])<.35:break
        self.assertLess(np.linalg.norm(goal-p[:2]),.35)
        self.assertGreater(start_dist-np.linalg.norm(goal-p[:2]),.5)

if __name__=='__main__':unittest.main()
