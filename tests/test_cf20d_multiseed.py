import copy
import unittest
from scripts.summarize_cf20d_multiseed import equal,stats,paired_episode,validate_eval

class TestCF20D(unittest.TestCase):
    def test_stats_seed_macro(self):
        s=stats([1.,2.,3.]);self.assertEqual(s,dict(n=3,mean=2.,sample_sd=1.))
        self.assertEqual(stats([None,2.]),dict(n=1,mean=2.,sample_sd=None))
    def test_numeric_equivalence(self):
        self.assertTrue(equal({'v':[1.00000000001,None]},{'v':[1.,None]}))
        self.assertFalse(equal({'v':[1.01]},{'v':[1.]}))
        self.assertFalse(equal({'v':1},{'q':1}))
    def test_pair_failed_time_excluded(self):
        def r(seed,method,outcome,seconds):
            return dict(seed=seed,method=method,outcome=outcome,sim_seconds=seconds,
                        takeover_fraction=.1,guard_fraction=.2,min_proxy_clearance_m=.3,
                        mean_excess_logit=.01,mean_modified_risk=.001)
        rows=[r(1,'cf','success',8),r(1,'abs','success',10),
              r(2,'cf','timeout',35),r(2,'abs','success',11)]
        got=paired_episode(rows,'cf','abs')
        self.assertEqual(got['mean']['time_delta_s'],-2)
        self.assertEqual(got['mean']['success_delta'],-.5)
        self.assertIsNone(got['per_mission'][1]['time_delta_s'])
    def test_incomplete_report(self):
        with self.assertRaises(ValueError):
            validate_eval(dict(protocol='wrong',settings={},episodes=[],complete=False),42,'clean')

if __name__=='__main__':unittest.main()
