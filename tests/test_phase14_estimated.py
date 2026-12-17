import unittest
import numpy as np
from warehouse_nav.planning.estimated_guard import depth_scan,control_estimated,EstimatedGuardCfg
from warehouse_nav.perception.rgbd_tracker import CVTracker,Detection
from warehouse_nav.planning.recovery import feasible

class EstimatedTests(unittest.TestCase):
    def setUp(self):
        self.scan=np.full(360,12.)
        self.goal=[3.,0.];self.pose=[0.,0.,0.];self.vel=[0.,0.]
        self.unknown=dict(status="missing",xy=None,velocity=None,position_sigma=None)
    def ctl(self,proposal,track=None,depth=None,coverage=1.):
        return control_estimated(proposal,self.goal,self.pose,self.vel,self.scan,self.scan if depth is None else depth,
                                 coverage,self.unknown if track is None else track)
    def test_depth_coverage_and_projection(self):
        K=np.array([[100,0,50],[0,100,50],[0,0,1]])
        q=[.5,-.5,.5,-.5]
        Z=np.full((100,100),20.)
        Z[35:75,40:60]=2.
        scan,coverage=depth_scan(Z,K,[.34,0,.45],q,self.pose,2)
        self.assertGreater(coverage,.2)
        self.assertAlmostEqual(scan[0],2.34,places=2)
        empty,coverage=depth_scan(np.full((100,100),20.),K,[.34,0,.45],q,self.pose)
        self.assertEqual(coverage,0.)
        self.assertTrue((empty==12).all())
    def test_missing_is_capped(self):
        a,d=self.ctl([.9,0])
        self.assertEqual(d["reason"],"unknown_speed_cap")
        self.assertFalse(d["track_used"]);self.assertAlmostEqual(a[0],.35)
        a,d=self.ctl([-.3,0]);self.assertEqual(a[0],0.)
    def test_depth_invalid_brakes(self):
        a,d=self.ctl([.4,0],coverage=0.)
        np.testing.assert_array_equal(a,[0,0]);self.assertTrue(d["no_safe_plan"])
    def test_depth_obstacle_blocks(self):
        depth=self.scan.copy();depth[0]=.35
        a,d=self.ctl([.9,0],depth=depth)
        np.testing.assert_array_equal(a,[0,0]);self.assertTrue(d["no_safe_plan"])
    def test_track_margin_and_coast(self):
        track=dict(status="observed",xy=[6.,4.],velocity=[0.,0.],position_sigma=.25)
        a,d=self.ctl([.5,0],track)
        self.assertTrue(d["track_used"]);self.assertAlmostEqual(d["position_margin_m"],.5)
        self.assertAlmostEqual(a[0],.5)
        a,d=self.ctl([.5,0],dict(track,status="coasting"))
        self.assertAlmostEqual(d["position_margin_m"],.7);self.assertLessEqual(a[0],.350001)
    def test_unrealistic_track_uses_unknown_cap(self):
        a,d=self.ctl([.7,0],dict(status="observed",xy=[6.,4.],velocity=[10.,0.],position_sigma=.25))
        self.assertFalse(d["track_used"]);self.assertLessEqual(a[0],.350001)
    def test_near_actor_not_safe(self):
        a,d=self.ctl([.5,0],dict(status="observed",xy=[.6,0.],velocity=[0.,0.],position_sigma=.2))
        np.testing.assert_array_equal(a,[0,0]);self.assertTrue(d["no_safe_plan"])

if __name__=="__main__":unittest.main()
