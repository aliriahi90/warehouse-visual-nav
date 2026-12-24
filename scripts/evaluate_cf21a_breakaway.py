"""Held-out static clutter evaluation, all five frozen methods; no retraining."""
import argparse,time,traceback
from pathlib import Path
import numpy as np
from warehouse_nav.rl.cf20 import PARAMETERS,FrozenBase,policy_hash
from warehouse_nav.rl.cf20c import MODES
from warehouse_nav.rl.cf21a import episode_geometry,add_geometric_labels,geometry_summary
from warehouse_nav.rl.cf21a_breakaway import PROTOCOL,validate_inputs,BreakawayCore
from warehouse_nav.rl.ppo13_common import atomic_json
from scripts.evaluate_cf20c_ppo import summarize
from scripts.audit_cf20c_fixed_state import score_state,summarize_fixed
from scripts.traffic_shutdown import close_app

def summarize_stress(rows):
    out=summarize(rows)
    for m,s in out.items():
        rr=[e for e in rows if e['method']==m]
        s.update(episode_mean_breakaway_fraction=float(np.mean([e['breakaway_fraction'] for e in rr])),
                 mean_breakaway_triggers=float(np.mean([e['breakaway_triggers'] for e in rr])),
                 mean_breakaway_completed=float(np.mean([e['breakaway_completed'] for e in rr])),
                 mean_breakaway_blocked=float(np.mean([e['breakaway_blocked'] for e in rr])),
                 episode_mean_total_intervention_fraction=float(np.mean([e['total_intervention_fraction'] for e in rr])),
                 near_proxy_rate=float(np.mean([e['near_proxy'] for e in rr])),
                 proxy_penetration_rate=float(np.mean([e['proxy_penetration'] for e in rr])),
                 mean_fraction_below_10cm=float(np.mean([e['fraction_below_10cm'] for e in rr])),
                 mean_peak_contact_force_n=float(np.mean([e['peak_base_contact_force_n'] for e in rr])))
    return out

def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('plan','flow-checkpoint','risk-dir','repair-dir','camera-audit','motion-audit',
                 'development-summary','model-root','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--training-seed',type=int,choices=[42,43,44],required=True)
    AppLauncher.add_app_launcher_args(p);a=p.parse_args()
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    plan,specs,meta,entries=validate_inputs(a);spec=specs['clutter']
    methods=['base',*MODES]
    meta.update(condition='clutter',scene=spec.metadata(),methods=methods,
        model_checkpoints={m:dict(checkpoint_sha256=r['checkpoint_sha256'],initial_policy_sha256=r['metadata']['initial_policy_sha256'],
        final_policy_sha256=r['final_policy_sha256'],actual_steps=r['actual_steps']) for m,(_,r) in entries.items()},
        diagnostic_stride=5,near_proxy_threshold_m=.10)
    a.enable_cameras=True;app=AppLauncher(a).app;finished=False
    try:
        from stable_baselines3 import PPO
        from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
        base=FrozenBase(a,meta)
        sim=WarehouseNavEnv(a.device,not a.headless,max_steps=PARAMETERS['max_steps'],scene_spec=spec)
        core=BreakawayCore(sim,base,spec,'standard')
        models={}
        for mode,(path,r) in entries.items():
            m=PPO.load(str(path),device='cpu')
            if m.num_timesteps!=r['actual_steps'] or policy_hash(m.policy)!=r['final_policy_sha256'] or m.observation_space.shape!=(core.dim,):
                raise ValueError('Loaded policy mismatch')
            models[mode]=m
        episodes=[];matched=[]
        def save(complete):
            atomic_json(out,dict(protocol=PROTOCOL,complete=complete,settings=meta,
                summary=summarize_stress(episodes),episodes=episodes,
                matched_summary=summarize_fixed(matched),geometry_summary=geometry_summary(matched),matched_states=matched))
        for j,mission in enumerate(plan['missions']):
            i=j%len(methods)
            for method in methods[i:]+methods[:i]:
                f=core.reset(mission);done=trunc=False
                while not(done or trunc):
                    if not app.is_running():raise RuntimeError('Interrupted')
                    # Only on the base rollout; scoring does not affect commands. Do NOT
                    # add diagnostic cost to controller latency.
                    sample=None
                    if method=='base' and core.active and core.step_index%5==0:
                        sample=add_geometric_labels(score_state(core,f,models,base),spec.actual())
                    t=time.perf_counter()
                    residual=np.zeros(2,np.float32) if method=='base' else models[method].predict(f,deterministic=True)[0]
                    inference_ms=(time.perf_counter()-t)*1000
                    f,_,done,trunc,row=core.step(residual);row['controller_ms']+=inference_ms
                    if sample is not None:
                        b=sample['arms']['base']
                        if not np.allclose(b['guard_command'],row['command'],atol=1e-6,rtol=0) or abs(b['risk']-row['modified_risk'])>1e-6:
                            raise RuntimeError('Zero-residual diagnostic mismatch')
                        matched.append(sample)
                e=core.episode();g=episode_geometry(e['trajectory'],spec.actual())
                if abs(g['min_proxy_clearance_m']-e['min_proxy_clearance_m'])>1e-7:raise RuntimeError('Clearance mismatch')
                e.update(method=method,requested_start=mission['start'],actual_start=core.start.tolist(),goal=mission['goal'],
                    target_index=mission['target_index'],**g)
                episodes.append(e);save(False)
                print({k:v for k,v in e.items() if k not in ('trajectory','decisions')},flush=True)
        if len(episodes)!=len(plan['missions'])*len(methods):raise RuntimeError('Incomplete benchmark')
        save(True);finished=True
    except BaseException:
        traceback.print_exc();raise
    finally:close_app(app,a.headless,finished)

if __name__=='__main__':main()
