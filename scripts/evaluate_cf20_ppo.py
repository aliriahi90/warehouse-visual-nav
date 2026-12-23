"""Deterministic fixed-final-checkpoint evaluation against frozen base."""
import argparse,time,traceback
from pathlib import Path
from collections import Counter
import numpy as np
from warehouse_nav.rl.cf20 import (MODES,PARAMETERS,PROTOCOL,add_common_args,validate_inputs,FrozenBase,NavCore,policy_hash)
from warehouse_nav.rl.ppo13_common import atomic_json,read_json,sha256
from scripts.traffic_shutdown import close_app

def matched_checkpoints(root,meta):
    entries={}
    for mode in MODES:
        p=Path(root)/mode;train=read_json(p/'training_plan.json');r=read_json(p/'complete.json')
        if (r['protocol']!=PROTOCOL or not r['complete'] or r['metadata']!=train or train['mode']!=mode
            or r['actual_steps']!=train['steps'] or r['checkpoint_sha256']!=sha256(p/'model.zip')):raise ValueError('Incomplete/mismatched model: '+mode)
        if set(train['mission_seeds'])&set(meta['mission_seeds']):raise ValueError('Training/evaluation seed overlap')
        if train['cohort']!='hard' or train['condition']!='clutter' or not all(83000<=s<84000 for s in train['mission_seeds']):raise ValueError('Wrong training scene')
        for k in ('protocol','parameters','guard_parameters','commit_parameters','base','samples','flow_steps','repair_steps','risk_weight','noise_seed','flow_sha256','risk_sha256','repair_sha256','repair_metadata'):
            if train[k]!=meta[k]:raise ValueError(f'Frozen training/eval mismatch: {k}')
        entries[mode]=(p/'model.zip',r)
    common=entries[MODES[0]][1]['metadata']
    for _,r in entries.values():
        if {k:v for k,v in r['metadata'].items() if k!='mode'}!={k:v for k,v in common.items() if k!='mode'}:raise ValueError('Training arms not matched')
    return entries

def summarize(episodes):
    out={}
    for method in sorted({e['method'] for e in episodes}):
        rr=[e for e in episodes if e['method']==method];succ=[e for e in rr if e['outcome']=='success']
        d=dict(episodes=len(rr),counts=dict(Counter(e['outcome'] for e in rr)),success_rate=len(succ)/len(rr),
               collision_rate=sum(e['outcome']=='collision' for e in rr)/len(rr),
               mean_success_sim_seconds=float(np.mean([e['sim_seconds'] for e in succ])) if succ else None,
               mean_success_path_efficiency=float(np.mean([e['path_efficiency'] for e in succ])) if succ else None,
               mean_final_distance_m=float(np.mean([e['final_distance_m'] for e in rr])),
               mean_min_proxy_clearance_m=float(np.mean([e['min_proxy_clearance_m'] for e in rr])))
        for k in ('active_fraction','guard_fraction','takeover_fraction','no_route_fraction','predicted_occupied_fraction','mean_controller_ms','p95_controller_ms',
                  'mean_base_risk','mean_modified_risk','mean_logit_delta','mean_excess_logit','mean_task_reward'):
            values=[e[k] for e in rr if e[k] is not None];d['episode_mean_'+k]=float(np.mean(values)) if values else None
        out[method]=d
    return out

def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__);add_common_args(p)
    p.add_argument('--model-root',required=True);p.add_argument('--condition',required=True,choices=['clutter','clean'])
    p.add_argument('--mission-seeds',type=int,nargs='+');p.add_argument('--output',required=True)
    AppLauncher.add_app_launcher_args(p);a=p.parse_args()
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    plan,specs,meta=validate_inputs(a)
    entries=matched_checkpoints(a.model_root,meta)
    if a.mission_seeds and (len(set(a.mission_seeds))!=len(a.mission_seeds) or not set(a.mission_seeds)<=set(meta['mission_seeds'])):raise ValueError('Invalid evaluation subset')
    missions=[m for m in plan['missions'] if not a.mission_seeds or m['seed'] in a.mission_seeds]
    models_meta={m:dict(checkpoint_sha256=r['checkpoint_sha256'],initial_policy_sha256=r['metadata']['initial_policy_sha256'],
                        final_policy_sha256=r['final_policy_sha256'],actual_steps=r['actual_steps']) for m,(_,r) in entries.items()}
    meta.update(condition=a.condition,scene=specs[a.condition].metadata(),methods=['base',*MODES],evaluated_seeds=[m['seed'] for m in missions],
                model_checkpoints=models_meta,train_plan_sha256=entries[MODES[0]][1]['metadata']['plan_sha256'],
                training_seed=entries[MODES[0]][1]['metadata']['seed'],training_mission_seeds=entries[MODES[0]][1]['metadata']['mission_seeds'])
    a.enable_cameras=True;app=AppLauncher(a).app;finished=False
    try:
        from stable_baselines3 import PPO
        from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
        base=FrozenBase(a,meta);spec=specs[a.condition]
        sim=WarehouseNavEnv(a.device,not a.headless,max_steps=PARAMETERS['max_steps'],scene_spec=spec)
        # Evaluate every arm using the same shared task/intervention reward; risk statistics still measured.
        core=NavCore(sim,base,spec,'standard')
        models={}
        for mode,(path,r) in entries.items():
            m=PPO.load(str(path),device='cpu')
            if m.num_timesteps!=r['actual_steps'] or policy_hash(m.policy)!=r['final_policy_sha256'] or m.observation_space.shape!=(core.dim,):raise ValueError('Loaded PPO policy mismatch')
            models[mode]=m
        rows=[]
        def save(complete):
            atomic_json(out,dict(protocol=PROTOCOL,complete=complete,smoke=a.mission_seeds is not None,settings=meta,summary=summarize(rows),episodes=rows))
        order0=meta['methods']
        for mission in missions:
            j=meta['mission_seeds'].index(mission['seed'])%len(order0)
            for method in order0[j:]+order0[:j]:
                f=core.reset(mission);done=trunc=False
                while not(done or trunc):
                    if not app.is_running():raise RuntimeError('Interrupted')
                    t=time.perf_counter()
                    residual=np.zeros(2,np.float32) if method=='base' else models[method].predict(f,deterministic=True)[0]
                    inference_ms=(time.perf_counter()-t)*1000
                    f,_,done,trunc,row=core.step(residual)
                    row['controller_ms']+=inference_ms
                episode=core.episode();episode.update(method=method,requested_start=mission['start'],actual_start=core.start.tolist(),goal=mission['goal'])
                rows.append(episode);save(False)
                print({k:v for k,v in episode.items() if k not in ('trajectory','decisions')},flush=True)
        if len(rows)!=len(missions)*len(order0):raise RuntimeError('Incomplete eval')
        save(True);print(summarize(rows),flush=True);finished=True
    except BaseException:
        traceback.print_exc();raise
    finally:close_app(app,a.headless,finished)
if __name__=='__main__':main()
