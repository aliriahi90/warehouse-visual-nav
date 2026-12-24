import copy,json,unittest
import numpy as np
from warehouse_nav.counterfactual.stress_plan import make_plan,validate_plan,COHORTS
from warehouse_nav.counterfactual.geometry import signed_clearance
from warehouse_nav.rl.cf21a import episode_geometry,add_geometric_labels,geometry_summary
from warehouse_nav.rl.cf20c import MODES

class TestCF21A(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans={cohort:json.loads(json.dumps(make_plan(cohort))) for cohort in COHORTS}
    def test_plan_geometry_and_balancing(self):
        all_seeds=set()
        for c,p in self.plans.items():
            specs=validate_plan(p)
            self.assertEqual([sum(m['target_index']==i for m in p['missions']) for i in range(3)],[4]*3)
            for m in p['missions']:
                self.assertNotIn(m['seed'],all_seeds);all_seeds.add(m['seed'])
                path=np.asarray(m['path'])
                self.assertGreaterEqual(signed_clearance(path,specs['clean'].actual()).min(),.17-1e-9)
                self.assertLessEqual(signed_clearance(path,[m['target_box']]).min(),-.2+1e-9)
                self.assertGreaterEqual(m['feasible_detour_length']/m['planned_length'],1.12)
                self.assertTrue(.2-1e-8<=abs(m['heading_offset_rad'])<=.35+1e-8)
        self.assertEqual(len(all_seeds),24)
    def test_deterministic(self):
        self.assertEqual(self.plans['offset_dim'],json.loads(json.dumps(make_plan('offset_dim'))))
    def test_tampered_scene(self):
        p=copy.deepcopy(self.plans['offset_dim']);p['scenes']['clutter']['actual_obstacles']=[]
        with self.assertRaises(ValueError):validate_plan(p)
    def test_near_proxy(self):
        result=episode_geometry([[0,0,0],[.02,0,0],[.08,0,0]],[(1.,0,1.,1.)])
        self.assertTrue(result['near_proxy']);self.assertTrue(result['proxy_penetration'])
        self.assertAlmostEqual(result['min_proxy_clearance_m'],-.01)
        self.assertEqual(result['fraction_below_10cm'],1.)
    def test_paired_labels(self):
        row=dict(base_chunk=[[.7,0.]]*10,pose=[0.,0.,0.],state=[3.,0.,.5,0.],
                 arms={m:dict(residual=[0.,0.],risk=.2) for m in ('base',*MODES)})
        add_geometric_labels(row,[(1.1,0,.5,.5)])
        s=geometry_summary([row])
        self.assertEqual(s['base']['hazardous'],1)
        self.assertEqual(s['base'],s['counterfactual'])
        self.assertIsNone(s['base']['mean_risk_nonhazard'])

if __name__=='__main__':unittest.main()
