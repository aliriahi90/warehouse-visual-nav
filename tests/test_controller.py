import unittest
import numpy as np
from warehouse_nav.simulation.isaac.controller import wheel_targets
class ControllerTests(unittest.TestCase):
    def test_straight(self): np.testing.assert_allclose(wheel_targets(.5,0),[5,5])
    def test_turn(self): np.testing.assert_allclose(wheel_targets(0,1),[-2.2,2.2])
    def test_stop(self): np.testing.assert_allclose(wheel_targets(0,0),[0,0])
