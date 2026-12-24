import unittest
from scripts.diagnose_cf21a_actuation import classify
class TestActuation(unittest.TestCase):
    def test_wheels_spin_stall(self):
        r=[dict(wheel_velocity=[2.,4.],physx_root_transform=[0.,0.,0.])]*6
        self.assertEqual(classify(r,[2.,4.],dict(displacement_m=0.,yaw_change_rad=0.,passed=False))['observation'],'wheel_tracking_with_chassis_stall')
    def test_joint_tracking_error(self):
        r=[dict(wheel_velocity=[0.,0.])]*6
        self.assertEqual(classify(r,[2.,4.],dict(displacement_m=0.,yaw_change_rad=0.,passed=False))['observation'],'wheel_tracking_error_with_chassis_stall')
    def test_cache_disagreement(self):
        r=[dict(wheel_velocity=[2.,4.],physx_root_transform=[0.,0.,0.]),dict(wheel_velocity=[2.,4.],physx_root_transform=[.3,0.,0.])]
        self.assertEqual(classify(r,[2.,4.],dict(displacement_m=0.,yaw_change_rad=0.,passed=False))['observation'],'cached_vs_physx_position_disagreement')
    def test_healthy_pivot(self):
        r=[dict(wheel_velocity=[-2.,2.])]*6
        self.assertEqual(classify(r,[-2.,2.],dict(displacement_m=0.,yaw_change_rad=.7,passed=True))['observation'],'motion_pass')
if __name__=='__main__':unittest.main()
