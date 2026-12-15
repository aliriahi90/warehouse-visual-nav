import unittest,numpy as np
from warehouse_nav.planning.dwa import choose,Expert
class ExpertV2Tests(unittest.TestCase):
    def test_align(self):
        a,d=choose([0,1],[0,0],np.full(360,12.)); self.assertEqual(a[0],0); self.assertGreater(a[1],0)
    def test_waypoint(self):
        e=Expert([[0,0],[0,.5],[0,1]]); np.testing.assert_allclose(e.waypoint(np.zeros(3)),[0,1])
