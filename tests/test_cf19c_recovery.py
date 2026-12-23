import unittest,numpy as np
from warehouse_nav.counterfactual.depth_recovery import DepthRecovery,densify,obstacle_points,tracker_command,alignment_command
from warehouse_nav.data.scenario_sampler import clear_line

def fixture():
    start=np.array([-3.,0.]);goal=np.array([3.,0.]);path=densify(np.stack([start,goal]))
    # Synthetic measured front face, NOT provided by the deployment API.
    pts=np.repeat(np.stack([np.full(11,-.3),np.linspace(-.35,.35,11)],1),4,axis=0)
    return start,goal,path,pts

class RecoveryTests(unittest.TestCase):
    def test_no_hazard_no_detour(self):
        s,g,p,_=fixture();r=DepthRecovery([],p,g)
        wp,d=r.update(np.r_[s,0.],0,np.empty((0,2)))
        self.assertFalse(d['active']);self.assertEqual(d['mode'],'nominal')
        self.assertAlmostEqual(wp[1],0.)
    def test_observed_route_blocked_and_replanned(self):
        s,g,p,pts=fixture();r=DepthRecovery([],p,g)
        wp,d=r.update(np.r_[s,0.],0,pts)
        self.assertEqual(d['mode'],'detour');self.assertEqual(d['replans'],1)
        self.assertGreater(np.max(np.abs(r.path[:,1])),.65)
        self.assertTrue(all(clear_line(r.grid,a,b) for a,b in zip(r.path[:-1],r.path[1:])))
        self.assertGreater(d['occupied_hits'],0)
        self.assertEqual(r.add_points(pts),0)
    def test_known_map_returns_not_added(self):
        s,g,p,pts=fixture();r=DepthRecovery([(0,0,.6,.8)],p,g)
        self.assertEqual(r.add_points(pts),0)
    def test_projection_and_floor_filter(self):
        # Optical z points forward along world x, optical y points down.
        K=np.array([[100.,0,8.],[0,100.,8.],[0,0,1.]])
        depth=np.ones((16,16,1),float)
        pts=obstacle_points(depth,K,[0.,0.,.35],[.5,-.5,.5,-.5],np.zeros(3),stride=2)
        self.assertGreater(len(pts),0)
        self.assertTrue(np.allclose(pts[:,0],1.))
    def test_analytic_tracker_detour(self):
        s,g,p,pts=fixture();r=DepthRecovery([],p,g);pose=np.r_[s,0.]
        for k in range(350):
            wp,d=r.update(pose,k,pts if k==0 else None)
            delta=wp-pose[:2];c,sn=np.cos(pose[2]),np.sin(pose[2])
            state=np.array([c*delta[0]+sn*delta[1],-sn*delta[0]+c*delta[1],0.,0.])
            cmd=alignment_command(state,d['active'])
            if cmd is None:cmd=tracker_command(state)
            # Exact ideal unicycle at commanded velocity, NOT Isaac dynamics.
            v,w=cmd*np.array([1.2,1.5]);angle=w*.1
            pose[:2]+=v*.1*np.sinc(angle/(2*np.pi))*np.array([np.cos(pose[2]+angle/2),np.sin(pose[2]+angle/2)])
            pose[2]+=angle
            if np.linalg.norm(pose[:2]-g)<.35:break
        self.assertLess(np.linalg.norm(pose[:2]-g),.35)
        self.assertGreater(r.replans,0)
if __name__=='__main__':unittest.main()
