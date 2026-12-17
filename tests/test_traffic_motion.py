"""Pure numerical tests of dynamic actor tracking and scan footprint."""
import unittest
import numpy as np
from warehouse_nav.simulation.traffic_motion import velocity_command,projected_box_extent
from warehouse_nav.simulation.dynamic_traffic import Track

class MotionTests(unittest.TestCase):
    def test_stationary(self):
        np.testing.assert_allclose(velocity_command([0,0,.45,0,0,0,1],[0,0],.45,1/60,.8),np.zeros(6))

    def test_exact_motion(self):
        track=Track((0,0),(3,0),.8,.5)
        pose=np.array([0.,0.,.45,0,0,0,1])
        max_error=0.
        for i in range(360):
            next_xy=track.position((i+1)/60)
            v=velocity_command(pose,next_xy,.45,1/60,track.speed)
            pose[:3]+=v[:3]/60
            max_error=max(max_error,float(np.linalg.norm(pose[:2]-next_xy)))
        self.assertLess(max_error,1e-5)

    def test_bounded_after_disturbance(self):
        v=velocity_command([0,0,0,0,0,1,0],[100,100],.45,1/60,.8)
        self.assertAlmostEqual(float(np.linalg.norm(v[:2])),1.15,places=5)
        self.assertAlmostEqual(float(v[2]),.5)
        self.assertAlmostEqual(float(np.linalg.norm(v[3:])),3.)

    def test_corrects_rotation(self):
        angle=.1
        pose=[0,0,.45,0,0,np.sin(angle/2),np.cos(angle/2)]
        v=velocity_command(pose,[0,0],.45,1/60,.8)
        self.assertAlmostEqual(float(v[-1]),-.8,places=5)
        np.testing.assert_allclose(v,velocity_command([*pose[:3],*(-np.asarray(pose[3:]))],[0,0],.45,1/60,.8))

    def test_rotated_footprint(self):
        q=[0,0,np.sin(np.pi/8),np.cos(np.pi/8)]
        np.testing.assert_allclose(projected_box_extent([0,0,.45,*q],.65,.85),[.65*np.sqrt(2)]*2)

    def test_invalid(self):
        with self.assertRaises(ValueError):velocity_command([0,0,.45,0,0,0,0],[0,0],.45,1/60,.8)

if __name__=="__main__":unittest.main()
