import unittest,numpy as np
from warehouse_nav.counterfactual.camera_calibration import compose_camera,visible_box_depth,audit_depth,pose_disagreement
from warehouse_nav.perception.rgbd_tracker import rotation_wxyz
from warehouse_nav.counterfactual.depth_recovery import obstacle_points,DepthRecovery,densify

class CameraTests(unittest.TestCase):
    def test_mount_axes(self):
        pos,q=compose_camera([1,2,.1],[1,0,0,0])
        np.testing.assert_allclose(pos,[1.34,2,.45])
        np.testing.assert_allclose(rotation_wxyz(q),[[0,0,1],[-1,0,0],[0,-1,0]],atol=1e-9)
    def test_turn_and_translation(self):
        pos,q=compose_camera([1,2,.1],[2**-.5,0,0,2**-.5])
        np.testing.assert_allclose(pos,[1,2.34,.45],atol=1e-9)
        np.testing.assert_allclose(rotation_wxyz(q)[:,2],[0,1,0],atol=1e-9)
        self.assertAlmostEqual(pose_disagreement(pos,q,pos,-q)['orientation_error_deg'],0.,places=5)
    def test_depth_audit_detects_stale_pose(self):
        K=np.array([[150.,0,56.],[0,150.,56.],[0,0,1.]])
        box=(2.,0.,.7,.7);shape=(112,112)
        p,q=compose_camera([.4,0,.1],[1,0,0,0])
        z,mask=visible_box_depth(K,p,q,box,shape)
        depth=np.where(mask,z,20.)
        self.assertTrue(audit_depth(depth,K,p,q,box)['passed'])
        oldp,oldq=compose_camera([0,0,.1],[1,0,0,0])
        self.assertFalse(audit_depth(depth,K,oldp,oldq,box)['passed'])
    def test_static_points_do_not_drift(self):
        K=np.array([[150.,0,56.],[0,150.,56.],[0,0,1.]])
        box=(2.,0.,.7,.7);shape=(112,112);r=DepthRecovery([],densify(np.array([[0,0],[4,0]])),[4,0])
        for x in (0.,.2,.4,.6):
            p,q=compose_camera([x,0,.1],[1,0,0,0])
            z,m=visible_box_depth(K,p,q,box,shape)
            pts=obstacle_points(np.where(m,z,20.),K,p,q,np.array([x,0,0.]))
            self.assertGreater(len(pts),0)
            np.testing.assert_allclose(pts[:,0],box[0]-box[2]/2,atol=1e-7)
            r.add_points(pts)
        cells=np.argwhere(r.hits)
        self.assertEqual(len(np.unique(cells[:,0])),1)
        self.assertTrue(r.route_blocked(np.array([0.,0.,0.])))
if __name__=='__main__':unittest.main()
