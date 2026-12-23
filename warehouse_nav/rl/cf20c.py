"""Phase20C: predeclared reward sensitivity, preserving all Phase20A files."""
import copy
from pathlib import Path
import numpy as np
from warehouse_nav.rl.cf20 import NavCore, PARAMETERS, PROTOCOL as BASE_PROTOCOL
from warehouse_nav.rl.ppo13_common import read_json, sha256

PROTOCOL='cf20c_reward_sensitivity_v1'
MODES=('standard','absolute','counterfactual','counterfactual_strong')
OBJECTIVES={
    'standard': {'absolute_weight':0.,'relative_weight':0.},
    'absolute': {'absolute_weight':.5,'relative_weight':0.},
    'counterfactual': {'absolute_weight':.5,'relative_weight':.02},
    'counterfactual_strong': {'absolute_weight':.5,'relative_weight':.2},
}
TRAIN_SEEDS=list(range(83000,83024))
FROZEN_KEYS=('protocol','frozen_protocol','objective_grid','parameters','guard_parameters',
             'commit_parameters','base','samples','flow_steps','repair_steps','risk_weight',
             'noise_seed','flow_sha256','risk_sha256','repair_sha256','repair_metadata')

def tag_metadata(meta):
    return dict(meta,protocol=PROTOCOL,frozen_protocol=BASE_PROTOCOL,
                objective_grid=copy.deepcopy(OBJECTIVES))

def apply_objective(row,mode):
    """Recompute only reward; diagnostics and physical commands remain identical."""
    weights=OBJECTIVES[mode]
    if row['policy_active']:
        p=float(row['modified_risk']); x=float(row['excess_logit'])
        if not np.isfinite([p,x]).all() or not 0<=p<=1 or not 0<=x<=PARAMETERS['relative_logit_cap']:
            raise ValueError('Invalid active critic output')
        absolute=weights['absolute_weight']*p
        relative=weights['relative_weight']*x
    else:
        absolute=relative=0.
    reward=float(row['task_reward']-absolute-relative-row['intervention_penalty']-row['residual_penalty'])
    if not np.isfinite(reward):raise ValueError('Invalid shaped reward')
    return dict(absolute_penalty=float(absolute),relative_penalty=float(relative),reward=reward)

class SensitivityCore(NavCore):
    def __init__(self,sim,base,spec,mode):
        if mode not in MODES:raise ValueError('Unknown mode')
        super().__init__(sim,base,spec,'standard')
        self.objective_mode=mode
    def step(self,residual):
        obs,_,done,trunc,row=super().step(residual)
        # NavCore appends this same row to self.rows. Keep episode summaries
        # and the reward received by PPO exactly consistent.
        if self.rows[-1] is not row:raise RuntimeError('Controller row identity changed')
        row.update(apply_objective(row,self.objective_mode))
        return obs,row['reward'],done,trunc,row

def matched_checkpoints(root,meta):
    """Allow ONLY the predeclared objective coefficients to differ between arms."""
    entries={}
    for mode in MODES:
        p=Path(root)/mode
        t=read_json(p/'training_plan.json'); r=read_json(p/'complete.json')
        if (r['protocol']!=PROTOCOL or not r['complete'] or r['metadata']!=t
                or t['mode']!=mode or t['objective_weights']!=OBJECTIVES[mode]
                or r['actual_steps']!=t['steps'] or r['checkpoint_sha256']!=sha256(p/'model.zip')):
            raise ValueError('Incomplete or mismatched checkpoint: '+mode)
        if set(t['mission_seeds'])&set(meta['mission_seeds']):raise ValueError('Training/evaluation seed overlap')
        if t['cohort']!='hard' or t['condition']!='clutter' or t['mission_seeds']!=TRAIN_SEEDS:
            raise ValueError('Wrong training scene or seed pool')
        for k in FROZEN_KEYS:
            if t[k]!=meta[k]:raise ValueError('Frozen metadata mismatch: '+k)
        entries[mode]=(p/'model.zip',r)
    common=entries[MODES[0]][1]['metadata']
    for _,r in entries.values():
        exclude=('mode','objective_weights')
        if {k:v for k,v in r['metadata'].items() if k not in exclude}!={k:v for k,v in common.items() if k not in exclude}:
            raise ValueError('Unmatched training protocol')
    return entries
