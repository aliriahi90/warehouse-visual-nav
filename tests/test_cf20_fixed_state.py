import copy
import unittest
from scripts.audit_cf20_fixed_state import summarize_fixed, ARMS
import math

def row(seed,step,d):
    arms={}
    for m,x in zip(ARMS,[0.,.2,.1,d]):
        arms[m]=dict(base_logit=-3.,modified_logit=-3.+x,logit_delta=x,
                     excess_logit=max(x,0.),risk=1/(1+math.exp(3-x)),
                     positive_delta=int(x>1e-5),residual_norm=0. if m=='base' else .4,
                     guard_intervened=0,predicted_grid_clear=1,progress_delta=x)
    return dict(seed=seed,step=step,arms=arms)

class FixedStateTests(unittest.TestCase):
    def test_macro_and_pooled(self):
        s=summarize_fixed([row(1,0,.2),row(1,5,.2),row(2,0,0)])
        self.assertEqual(s['states'],3)
        self.assertAlmostEqual(s['pooled']['arms']['counterfactual']['excess_logit'],.4/3)
        self.assertAlmostEqual(s['mission_macro']['arms']['counterfactual']['excess_logit'],.1)
        self.assertAlmostEqual(s['mission_macro']['counterfactual_minus_control']['absolute']['excess_logit'],0.)
    def test_missing_arm(self):
        r=row(1,0,.2);del r['arms']['absolute']
        with self.assertRaises(ValueError):summarize_fixed([r])
    def test_duplicate(self):
        r=row(1,0,.2)
        with self.assertRaises(ValueError):summarize_fixed([r,copy.deepcopy(r)])
    def test_mismatched_base(self):
        r=row(1,0,.2);r['arms']['absolute']['base_logit']+=.1
        with self.assertRaises(ValueError):summarize_fixed([r])
    def test_identity(self):
        r=row(1,0,.2);r['arms']['base']['residual_norm']=.1
        with self.assertRaises(ValueError):summarize_fixed([r])
    def test_negative_delta(self):
        s=summarize_fixed([row(1,0,-.2)])
        self.assertAlmostEqual(s['pooled']['arms']['counterfactual']['logit_delta'],-.2)
        self.assertEqual(s['pooled']['arms']['counterfactual']['excess_logit'],0.)
        self.assertEqual(s['pooled']['counterfactual_minus_control']['standard']['excess_lower_fraction'],1.)
    def test_empty(self):
        self.assertEqual(summarize_fixed([])['states'],0)
    def test_nonfinite(self):
        r=row(1,0,.2);r['arms']['counterfactual']['risk']=float('nan')
        with self.assertRaises(ValueError):summarize_fixed([r])

if __name__=='__main__':unittest.main()
