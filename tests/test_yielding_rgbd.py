import unittest
import numpy as np
from warehouse_nav.planning.yielding_guard import YieldConfig,rollout,evaluate,choose_yielding
from warehouse_nav.perception.rgbd_tracker import CVTracker,Detection,backproject,rotation_wxyz,detect_red_box

class YieldingTests(unittest.TestCase):
    def test_rollout_brakes(self):
        cfg=YieldConfig()
        ts,xy,yaw=rollout([[.5,0]],np.zeros(2),cfg)
        self.assertAlmostEqual(ts[-1],4.)
        self.assertGreater(xy[0,-1,0],.5)
        np.testing.assert_allclose(xy[0,-1],xy[0,-2],atol=1e-8)
        np.testing.assert_allclose(yaw,0)
    def test_clear_accepted(self):
        action,diag=choose_yielding([.4,0],[1.,0.],[0,0,0],[.4,0],np.full(360,12.),[8,8],[0,0])
        np.testing.assert_allclose(action,[.4,0]);self.assertEqual(diag["reason"],"accepted")
    def test_stationary_can_be_unsafe(self):
        scan=np.full(360,12.)
        result=evaluate([[0,0]], [0,0,0],[0,0],scan,[2.,.58],[-.65,0])
        self.assertFalse(result["safe"][0])
        action,diag=choose_yielding([.4,0],[2.,0.],[0,0,0],[0,0],scan,[2.7,.58],[-.65,0])
        self.assertFalse(diag["no_safe_plan"])
        self.assertGreater(np.linalg.norm(action),0.)
        self.assertTrue(evaluate([action],[0,0,0],[0,0],scan,[2.7,.58],[-.65,0])["safe"][0])
    def test_no_safe_plan_is_not_safe_stop(self):
        action,diag=choose_yielding([.4,0],[1.,0.],[0,0,0],[0,0],np.full(360,12.),[.1,0],[-.5,0])
        np.testing.assert_allclose(action,0);self.assertTrue(diag["no_safe_plan"])
    def test_world_rotation_consistency(self):
        r=evaluate([[.4,.2]],[0,0,0],[.4,0],np.full(360,12.),[2,1],[-.5,0])
        rr=evaluate([[.4,.2]],[0,0,np.pi/2],[.4,0],np.full(360,12.),[-1,2],[0,-.5])
        np.testing.assert_allclose(r["dynamic"],rr["dynamic"])

class TrackerTests(unittest.TestCase):
    def test_backprojection(self):
        K=np.array([[100,0,50],[0,100,50],[0,0,1]])
        q=[.5,-.5,.5,-.5] # optical z forward world X
        R=rotation_wxyz(q)
        p=backproject(np.array([50]),np.array([50]),np.array([2]),K,[1,2,.4],q)
        np.testing.assert_allclose(p,[[1,2,.4]+2*R[:,2]],atol=1e-8)
    def test_color_detector_and_projection(self):
        q=[.5,-.5,.5,-.5];K=np.array([[100,0,50],[0,100,50],[0,0,1]])
        rgb=np.zeros((100,100,3),np.uint8);rgb[30:70,35:65]=[220,75,35]
        d=np.full((100,100),20.);d[30:70,35:65]=2.
        det,mask=detect_red_box(rgb,d,K,[0,0,.45],q)
        self.assertIsNotNone(det);self.assertGreater(det.pixels,100);self.assertTrue(mask[50,50])
        self.assertLess(np.linalg.norm(det.xy-np.array([2.325,0])),.15)
    def test_kalman_velocity_and_expiry(self):
        tr=CVTracker()
        for i in range(30):
            row=tr.step(Detection(np.array([i*.1*.6,0]),.1,100,(0,0,10,10)))
        self.assertEqual(row["status"],"observed")
        self.assertLess(abs(row["velocity"][0]-.6),.12)
        row=tr.step(None);self.assertEqual(row["status"],"coasting")
        for _ in range(10):row=tr.step(None)
        self.assertEqual(row["status"],"missing")
    def test_outlier_rejected(self):
        tr=CVTracker()
        for i in range(5):row=tr.step(Detection(np.array([i*.02,0]),.1,100,(0,0,1,1)))
        row=tr.step(Detection(np.array([10.,10.]),.1,100,(0,0,1,1)))
        self.assertFalse(row["accepted"]);self.assertEqual(row["status"],"coasting")

if __name__=="__main__":unittest.main()
