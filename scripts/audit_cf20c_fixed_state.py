"""Compare deterministic residuals on states visited by the frozen base only.

Hypothetical proposals are scored, never executed; this does not estimate
counterfactual physical collision outcomes.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from warehouse_nav.rl.cf20c import MODES, tag_metadata, matched_checkpoints
ARMS = ('base', *MODES)
AUDIT_PROTOCOL = 'cf20c_fixed_base_states_v1'
MEASURES = ('risk', 'logit_delta', 'excess_logit', 'positive_delta',
            'residual_norm', 'guard_intervened', 'predicted_grid_clear',
            'progress_delta')

def summarize_fixed(rows):
    """All comparisons are paired by seed and tick; report mission macro and pooled means."""
    groups = {}
    seen = set()
    for row in rows:
        key = (row['seed'], row['step'])
        if key in seen or set(row['arms']) != set(ARMS):
            raise ValueError('Duplicate state or missing arm')
        seen.add(key)
        aa = row['arms']
        logits = [aa[m]['base_logit'] for m in ARMS]
        if not np.isfinite(logits).all() or np.ptp(logits) > 2e-5:
            raise ValueError('Base logits differ on matched state')
        for m in ARMS:
            a = aa[m]
            if not np.isfinite([a[k] for k in MEASURES]).all() or not np.isfinite(a['modified_logit']):
                raise ValueError('Nonfinite comparison')
            if abs(a['logit_delta'] - (a['modified_logit']-a['base_logit'])) > 1e-8:
                raise ValueError('Inconsistent delta')
        if abs(aa['base']['logit_delta']) > 1e-5 or aa['base']['residual_norm'] != 0:
            raise ValueError('Nonzero base residual/risk shift')
        groups.setdefault(key[0], []).append(row)
    def stats(rr):
        arms = {m: {k: float(np.mean([r['arms'][m][k] for r in rr])) for k in MEASURES} for m in ARMS}
        paired = {}
        for c in ARMS[:-1]:
            d = {k: float(np.mean([r['arms']['counterfactual_strong'][k]-r['arms'][c][k]
                                  for r in rr])) for k in ('logit_delta','excess_logit','risk','progress_delta')}
            dd = np.array([r['arms']['counterfactual_strong']['excess_logit']-r['arms'][c]['excess_logit'] for r in rr])
            d.update(excess_lower_fraction=float(np.mean(dd < -1e-5)), excess_tie_fraction=float(np.mean(abs(dd)<=1e-5)))
            paired[c] = d
        return dict(arms=arms, strong_minus_control=paired)
    if not rows:
        return dict(states=0, missions_with_states=0, pooled=None, mission_macro=None, per_mission={})
    per = {str(s): dict(states=len(rr), **stats(rr)) for s,rr in sorted(groups.items())}
    pooled = stats(rows)
    macro = {section: {m: {k: float(np.mean([x[section][m][k] for x in per.values()]))
                          for k in vals} for m,vals in v.items()} for section,v in pooled.items()}
    return dict(states=len(rows), missions_with_states=len(groups), pooled=pooled, mission_macro=macro, per_mission=per)

def score_state(core, features, models, base):
    from warehouse_nav.rl.cf20 import compose_chunk, sigmoid, PARAMETERS
    from warehouse_nav.counterfactual.execution_guard import guard_action
    from warehouse_nav.counterfactual.flow_rerank import progress_for_actions
    selected = core.selected
    chunk = selected['chunk']
    original_progress = float(progress_for_actions(core.state, chunk[None])[0])
    results = {}
    for method in ARMS:
        residual = (np.zeros(2,np.float32) if method == 'base' else
                    np.asarray(models[method].predict(features, deterministic=True)[0],np.float32))
        if residual.shape != (2,) or not np.isfinite(residual).all():
            raise ValueError('Invalid residual')
        residual = np.clip(residual,-1,1)
        modified = compose_chunk(chunk,residual)
        b,m = base.paired_logits(selected,modified)
        delta = m-b
        cmd,guard = guard_action(core.tracker.grid,core.pose,core.state,modified[0],core.valid)
        progress = float(progress_for_actions(core.state,modified[None])[0])
        results[method] = dict(base_logit=b,modified_logit=m,risk=sigmoid(m),logit_delta=delta,
            excess_logit=float(np.clip(delta,0,PARAMETERS['relative_logit_cap'])),
            positive_delta=int(delta>1e-5),residual_norm=float(np.linalg.norm(residual)),
            residual=residual.tolist(),proposal=modified[0].tolist(),guard_command=cmd.tolist(),
            guard_intervened=int(guard['intervened']),predicted_grid_clear=int(guard['predicted_grid_clear']),
            guard_reason=guard['reason'],progress_delta=progress-original_progress)
    return dict(seed=core.seed,step=core.step_index,pose=core.pose.tolist(),state=core.state.tolist(),
                selected_index=selected['index'],base_chunk=chunk.tolist(),arms=results)

def main():
    from isaaclab.app import AppLauncher
    from warehouse_nav.rl.cf20 import (PARAMETERS,add_common_args,validate_inputs,
                                       FrozenBase,NavCore,policy_hash)
    from warehouse_nav.rl.ppo13_common import atomic_json
    from scripts.traffic_shutdown import close_app
    p=argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument('--audit-plan',required=True)
    p.add_argument('--model-root',required=True)
    p.add_argument('--stride',type=int,default=5)
    p.add_argument('--output',required=True)
    AppLauncher.add_app_launcher_args(p)
    a=p.parse_args()
    if a.stride<1:raise ValueError('Stride must be positive')
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    plan,specs,meta=validate_inputs(a,training=True)
    meta=tag_metadata(meta)
    if meta['mission_seeds'] != list(range(83100,83106)):
        raise ValueError('Use the six fixed diagnostic seeds 83100..83105')
    entries=matched_checkpoints(a.model_root,meta)
    initial_hashes={r['metadata']['initial_policy_sha256'] for _,r in entries.values()}
    if len(initial_hashes)!=1:raise ValueError('Initial policy mismatch')
    meta.update(condition='clutter',scene=specs['clutter'].metadata(),stride=a.stride,
                sampling='every stride-th physical tick when learned policy active; frozen base visitation',
                train_plan_sha256=entries[MODES[0]][1]['metadata']['plan_sha256'],
                training_mission_seeds=entries[MODES[0]][1]['metadata']['mission_seeds'],
                models={m:dict(checkpoint_sha256=r['checkpoint_sha256'],final_policy_sha256=r['final_policy_sha256'],
                               actual_steps=r['actual_steps']) for m,(_,r) in entries.items()})
    a.enable_cameras=True;app=AppLauncher(a).app;finished=False
    try:
        from stable_baselines3 import PPO
        from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
        base=FrozenBase(a,meta);spec=specs['clutter']
        sim=WarehouseNavEnv(a.device,not a.headless,max_steps=PARAMETERS['max_steps'],scene_spec=spec)
        core=NavCore(sim,base,spec,'standard')
        models={}
        for mode,(path,r) in entries.items():
            m=PPO.load(str(path),device='cpu')
            if m.num_timesteps!=r['actual_steps'] or policy_hash(m.policy)!=r['final_policy_sha256'] or m.observation_space.shape!=(core.dim,):
                raise ValueError('Loaded policy mismatch')
            models[mode]=m
        rows=[];episodes=[]
        def save(complete):
            atomic_json(out,dict(protocol=AUDIT_PROTOCOL,complete=complete,settings=meta,
                base_outcomes=dict(Counter(x['outcome'] for x in episodes)),summary=summarize_fixed(rows),
                base_episodes=episodes,matched_states=rows))
        for mission in plan['missions']:
            f=core.reset(mission);done=trunc=False;before=len(rows)
            while not(done or trunc):
                if not app.is_running():raise RuntimeError('Interrupted')
                matched=None
                if core.active and core.step_index%a.stride==0:
                    matched=score_state(core,f,models,base)
                f,_,done,trunc,actual=core.step(np.zeros(2,np.float32))
                if matched is not None:
                    bb=matched['arms']['base']
                    if not np.allclose(bb['guard_command'],actual['command'],atol=1e-6,rtol=0) or abs(bb['risk']-actual['modified_risk'])>1e-6:
                        raise RuntimeError('Fixed audit differs from actual zero-residual base execution')
                    rows.append(matched)
            e=core.episode()
            episodes.append(dict(seed=e['seed'],outcome=e['outcome'],steps=e['steps'],sampled_states=len(rows)-before,
                                active_fraction=e['active_fraction'],sim_seconds=e['sim_seconds']))
            save(False);print(episodes[-1],flush=True)
        if len(episodes)!=len(plan['missions']) or not rows:raise RuntimeError('Incomplete or empty diagnostic')
        save(True);print(summarize_fixed(rows)['mission_macro'],flush=True);finished=True
    finally:close_app(app,a.headless,finished)

if __name__=='__main__':main()
