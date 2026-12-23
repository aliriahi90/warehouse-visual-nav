import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from warehouse_nav.rl.cf20 import reward_parts,NavCore
from warehouse_nav.rl.cf20c import (PROTOCOL,MODES,OBJECTIVES,TRAIN_SEEDS,FROZEN_KEYS,
    tag_metadata,apply_objective,SensitivityCore,matched_checkpoints)
from warehouse_nav.rl.ppo13_common import sha256
from scripts.audit_cf20c_fixed_state import summarize_fixed,ARMS

class TestCF20C(unittest.TestCase):
    def base_row(self,active=True,modified=-1.,base=-2.):
        return dict(policy_active=active,**reward_parts(.5,'standard',active,modified,base,[.5,-.5],True))
    def test_legacy_parity(self):
        for active in (True,False):
            for modified in (-3.,-1.,20.):
                for mode in MODES[:3]:
                    r=self.base_row(active,modified)
                    got=apply_objective(r,mode)
                    old=reward_parts(.5,mode,active,modified,-2.,[.5,-.5],True)
                    self.assertEqual(got,{k:old[k] for k in got})
    def test_strong_is_10x(self):
        r=self.base_row()
        a,b,c=[apply_objective(r,m) for m in MODES[1:]]
        self.assertAlmostEqual(c['relative_penalty'],10*b['relative_penalty'])
        self.assertEqual(a['absolute_penalty'],c['absolute_penalty'])
        self.assertAlmostEqual(b['reward']-c['reward'],.18)
    def test_inactive_negative_and_cap(self):
        for active,modified,w in [(False,-1.,0),(True,-3.,0),(True,20.,.4)]:
            self.assertAlmostEqual(apply_objective(self.base_row(active,modified),'counterfactual_strong')['relative_penalty'],w)
    def test_bad_risk(self):
        r=self.base_row();r['modified_risk']=float('nan')
        with self.assertRaises(ValueError):apply_objective(r,'counterfactual')
    def test_actual_transition_reward_and_log_agree(self):
        r=self.base_row()
        c=object.__new__(SensitivityCore);c.rows=[r];c.objective_mode='counterfactual_strong'
        with patch.object(NavCore,'step',return_value=(None,r['reward'],False,False,r)):
            _,reward,_,_,actual=c.step([0,0])
        self.assertIs(c.rows[-1],actual)
        self.assertEqual(reward,c.rows[-1]['reward'])
        self.assertAlmostEqual(actual['relative_penalty'],.2)
    def test_manifest_matching_and_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            meta=tag_metadata({k:'frozen' for k in FROZEN_KEYS});meta['mission_seeds']=[81000]
            shared=dict(meta,mission_seeds=TRAIN_SEEDS,cohort='hard',condition='clutter',seed=42,steps=8192,
                initial_policy_sha256='same')
            def write(mode,t):
                p=root/mode;p.mkdir(exist_ok=True);(p/'model.zip').write_bytes(mode.encode())
                (p/'training_plan.json').write_text(json.dumps(t))
                r=dict(protocol=PROTOCOL,complete=True,metadata=t,actual_steps=t['steps'],checkpoint_sha256=sha256(p/'model.zip'))
                (p/'complete.json').write_text(json.dumps(r))
            for m in MODES:write(m,dict(shared,mode=m,objective_weights=OBJECTIVES[m]))
            self.assertEqual(set(matched_checkpoints(root,meta)),set(MODES))
            with self.assertRaises(ValueError):matched_checkpoints(root,dict(meta,mission_seeds=[83000]))
            m=MODES[-1];t=dict(shared,mode=m,objective_weights=OBJECTIVES[m],seed=43);write(m,t)
            with self.assertRaises(ValueError):matched_checkpoints(root,meta)
            t['seed']=42;t['objective_weights']={'absolute_weight':.5,'relative_weight':.3};write(m,t)
            with self.assertRaises(ValueError):matched_checkpoints(root,meta)
    def test_five_arm_paired_summary(self):
        aa={}
        for m,d in zip(ARMS,[0.,.2,.1,.3,.05]):
            aa[m]=dict(base_logit=-3.,modified_logit=-3.+d,logit_delta=d,
                       risk=.1,excess_logit=d,positive_delta=int(d>0),residual_norm=float(d),
                       guard_intervened=0,predicted_grid_clear=1,progress_delta=d)
        s=summarize_fixed([dict(seed=1,step=0,arms=aa)])
        self.assertAlmostEqual(s['mission_macro']['strong_minus_control']['counterfactual']['excess_logit'],-.25)
        self.assertAlmostEqual(s['pooled']['strong_minus_control']['absolute']['excess_lower_fraction'],1)
        del aa['counterfactual']
        with self.assertRaises(ValueError):summarize_fixed([dict(seed=1,step=0,arms=aa)])

if __name__=='__main__':unittest.main()
