import copy,unittest
import numpy as np
from warehouse_nav.counterfactual.physical_audit import *

class PhysicalAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans={c:make_plan(c) for c in COHORTS}
    def test_reserved_plan(self):
        for c,p in self.plans.items():
            self.assertEqual(len(p['fixtures']),COUNT);validate_plan(p)
            seeds={f['seed'] for f in p['fixtures']}
            self.assertFalse(seeds&{f['seed'] for f in make_plan(c,True)['fixtures']})
            for f in p['fixtures']:
                risk=np.asarray(f['risk']);certain=np.asarray(f['certain']).astype(bool).all(0)
                self.assertFalse(risk[0].any())
                self.assertTrue(((risk[1]>risk[2])&certain).any())
                self.assertTrue(((risk[2]>risk[1])&certain).any())
    def test_tampered_plan(self):
        p=copy.deepcopy(self.plans['default_bright']);p['fixtures'][0]['actions'][0][0][0]=.123
        with self.assertRaises(ValueError):validate_plan(p)
    def test_reset(self):
        self.assertTrue(reset_ok([0,0,0],[.01,0,.01],[1,0,0,0]))
        self.assertFalse(reset_ok([0,0,0],[.10,0,.01],[1,0,0,0]))
        self.assertFalse(reset_ok([0,0,0],[0,0,0],[1,0,.10,0]))
    def test_contact_separate_from_geometry(self):
        a=physical_metrics([[0,0,0],[.1,0,0]],[1],[(.5,0,.2,.2)])
        self.assertTrue(a['executed_proxy_hazard']);self.assertFalse(a['contact_event'])
        b=physical_metrics([[0,0,0],[.1,0,0]],[101],[])
        self.assertTrue(b['contact_event']);self.assertFalse(b['executed_proxy_hazard'])
    def rows(self):
        rows=[]
        for i in range(2):
            for v in VIEWS:
                y=v==('left' if i==0 else 'right')
                l=2 if y else -2
                pred={m:dict(logit=l if m=='interaction_cf' else -l,
                    probability=float(1/(1+np.exp(-(l if m=='interaction_cf' else -l))))) for m in METHODS}
                rows.append(dict(seed=93000,cohort='default_bright',candidate=i,view=v,reset_pass=True,camera_pass=True,
                    start_pose=[0,0,0],initial_state=[2,0,0,0],contact_event=y,
                    analytic_hazard=y,analytic_certain=True,measured_displacement_m=.1,predictions=pred))
        return rows
    def test_measured_interaction_switch(self):
        s=summarize(self.rows())
        self.assertEqual(s['eligible_triplets'],2)
        self.assertEqual(s['methods']['interaction_cf']['contact_interaction_fixture_macro_accuracy'],1.)
        self.assertEqual(s['methods']['bce']['contact_interaction_fixture_macro_accuracy'],0.)
        self.assertLess(s['methods']['interaction_cf']['contact_macro_brier_minus_bce'],0)
    def test_pair_gate_and_no_opposing_pairs(self):
        r=self.rows();r[0]['camera_pass']=False;s=summarize(r)
        self.assertEqual(s['invalid_triplets'],1)
        self.assertIsNone(s['methods']['interaction_cf']['contact_interaction_fixture_macro_accuracy'])
        r=self.rows();r[0]['initial_state'][2]=.1
        self.assertEqual(summarize(r)['invalid_triplets'],1)
    def test_missing_trial(self):
        with self.assertRaises(ValueError):summarize(self.rows()[:-1])
if __name__=='__main__':unittest.main()
