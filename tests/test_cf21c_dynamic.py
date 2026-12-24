import copy,unittest
import numpy as np
from warehouse_nav.counterfactual.dynamic_stress import *
from warehouse_nav.simulation.dynamic_traffic import Track

class DynamicTests(unittest.TestCase):
    def test_balanced_reserved_missions(self):
        for c in COHORTS:
            p=make_plan(c);s=validate_plan(p);self.assertEqual(len(p['missions']),12)
            self.assertEqual({t:sum(m['traffic_type']==t for m in p['missions']) for t in TYPES},{t:4 for t in TYPES})
            self.assertFalse({m['seed'] for m in p['missions']}&{m['seed'] for m in make_plan(c,True)['missions']})
            for m in p['missions']:
                t=track_for(m)
                np.testing.assert_allclose(t.position(100),t.end)
                self.assertTrue(clear_line(Grid(s.actual(),inflation=.60),m['start'][:2],m['goal']))
    def test_plan_tamper(self):
        p=make_plan('default_bright',True);p['missions'][0]['track']['speed']+=.1
        with self.assertRaises(ValueError):validate_plan(p)
    def test_depth_refresh_and_expiration(self):
        # Keep map static obstacle separate from online cell.
        tr=ExpiringDepthRecovery([(5.,5.,1.,1.)],[[0.,0.],[1.,0.],[2.,0.]],[2.,0.])
        cell=tr.grid.cell([1.,0.]);static=tr.grid.cell([5.,5.])
        pts=np.repeat([[1.,0.]],3,axis=0)
        tr.now=0;tr.add_points(pts);self.assertTrue(tr.hits[cell]);self.assertFalse(tr.grid.free(cell))
        tr.now=8;tr.add_points(pts);self.assertEqual(tr.last_seen[cell],8)
        tr.update([0.,0.,0.],17,np.empty((0,2)));self.assertTrue(tr.hits[cell])
        tr.update([0.,0.,0.],18,np.empty((0,2)));self.assertFalse(tr.hits[cell]);self.assertTrue(tr.grid.free(cell))
        self.assertFalse(tr.grid.free(static))
    def test_dynamic_proxy_and_extent(self):
        tr=Track((0.,0.),(1.,0.),1.,0.)
        t0=[0.,0.,.45,0.,0.,0.,1.];t1=[.1,0.,.45,0.,0.,0.,1.]
        self.assertEqual(len(actor_box(t0)),4)
        e=trajectory_metrics([[1.5,0.,0.],[.5,0.,0.]],[t0,t1],[],tr)
        self.assertTrue(e['dynamic_proxy_penetration']);self.assertAlmostEqual(e['max_actor_xy_tracking_error_m'],0.)
        self.assertAlmostEqual(e['actor_travel_m'],.1)
    def test_gate_checks_motion_contact_and_camera(self):
        t=[[0,0,.45,0,0,0,1],[1.2,0,.45,0,0,0,1]]
        self.assertTrue(gate_metrics(t,[0],[{'passed':True}]*3,.15)['gate_pass'])
        self.assertFalse(gate_metrics(t,[101],[{'passed':True}]*3,.15)['gate_pass'])
        self.assertFalse(gate_metrics(t,[0],[{'passed':False}]*3,.15)['gate_pass'])
        self.assertFalse(gate_metrics(t,[0],[{'passed':True}]*3,.05)['gate_pass'])
if __name__=='__main__':unittest.main()
