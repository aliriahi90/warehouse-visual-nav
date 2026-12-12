import unittest
import numpy as np
from warehouse_nav.planning.astar import Grid
from warehouse_nav.planning.dwa import choose
class PlanningTests(unittest.TestCase):
    def test_detour(self):
        g=Grid([(0,0,2,6)]); p=g.plan([-5,0],[5,0]); self.assertTrue(all(g.free(g.cell(x)) for x in p)); self.assertGreater(abs(p[:,1]).max(),3)
    def test_blocked_goal(self):
        with self.assertRaises(ValueError): Grid([(0,0,2,2)]).plan([-5,0],[0,0])
    def test_forward(self):
        a,d=choose([2,0],[0,0],np.full(360,12)); self.assertGreater(a[0],0); self.assertAlmostEqual(a[1],0)
    def test_stop(self):
        a,d=choose([2,0],[.5,0],np.full(360,.2)); self.assertTrue(d['blocked']); np.testing.assert_equal(a,[0,0])
    def test_turn(self):
        a,d=choose([0,2],[0,0],np.full(360,12)); self.assertGreater(a[1],0)
