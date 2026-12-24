"""Frozen five-arm navigation benchmark with collision-enabled scripted traffic."""
import argparse,time,traceback
from pathlib import Path
import numpy as np
from warehouse_nav.rl.cf20 import PARAMETERS,FrozenBase,policy_hash
from warehouse_nav.rl.cf20c import MODES
from warehouse_nav.rl.cf21c import PROTOCOL,validate_inputs,DynamicCore
from warehouse_nav.rl.ppo13_common import atomic_json
from scripts.evaluate_cf20c_ppo import summarize
from scripts.traffic_shutdown import close_app

def summarize_dynamic(rows):
    s=summarize(rows)
    for m,r in s.items():
        e=[x for x in rows if x['method']==m]
        for k in ('min_dynamic_proxy_clearance_m','min_static_proxy_clearance_m','dynamic_near_proxy','dynamic_proxy_penetration',
                  'dynamic_fraction_below_10cm','actor_travel_m','max_nonterminal_actor_tracking_error_m','total_intervention_fraction',
                  'breakaway_fraction','peak_base_contact_force_n'):
            r['mean_'+k]=float(np.mean([x[k] for x in e]))
    return s

def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('plan','gate','flow-checkpoint','risk-dir','repair-dir','development-summary','model-root','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--training-seed',type=int,choices=[42,43,44],required=True)
    AppLauncher.add_app_launcher_args(p);a=p.parse_args();out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True);plan,spec,meta,entries=validate_inputs(a)
    methods=['base',*MODES]
    meta.update(scene=spec.metadata(),methods=methods,condition='dynamic_traffic',
        model_checkpoints={m:dict(checkpoint_sha256=r['checkpoint_sha256'],initial_policy_sha256=r['metadata']['initial_policy_sha256'],
            final_policy_sha256=r['final_policy_sha256'],actual_steps=r['actual_steps']) for m,(_,r) in entries.items()})
    a.enable_cameras=True;app=AppLauncher(a).app;finished=False
    try:
        from stable_baselines3 import PPO
        from warehouse_nav.simulation.isaac.cf21c_traffic_env import CounterfactualTrafficEnv
        base=FrozenBase(a,meta);sim=CounterfactualTrafficEnv(a.device,not a.headless,max_steps=PARAMETERS['max_steps'],scene_spec=spec)
        core=DynamicCore(sim,base,spec,'standard');models={};meta['actor_model']=sim.ACTOR_MODEL
        for mode,(path,r) in entries.items():
            model=PPO.load(str(path),device='cpu')
            if model.num_timesteps!=r['actual_steps'] or policy_hash(model.policy)!=r['final_policy_sha256'] or model.observation_space.shape!=(core.dim,):raise ValueError('Loaded policy mismatch')
            models[mode]=model
        episodes=[]
        def save(complete):
            atomic_json(out,dict(protocol=PROTOCOL,complete=complete,settings=meta,episodes=episodes,summary=summarize_dynamic(episodes)))
        for j,mission in enumerate(plan['missions']):
            i=j%len(methods)
            for method in methods[i:]+methods[:i]:
                f=core.reset(mission);done=trunc=False
                while not(done or trunc):
                    if not app.is_running():raise RuntimeError('Interrupted')
                    t=time.perf_counter();res=np.zeros(2,np.float32) if method=='base' else models[method].predict(f,deterministic=True)[0]
                    inference_ms=(time.perf_counter()-t)*1000
                    f,_,done,trunc,row=core.step(res);row['controller_ms']+=inference_ms
                e=core.episode();e.update(method=method,requested_start=mission['start'],actual_start=core.start.tolist(),goal=mission['goal'])
                episodes.append(e);save(False)
                print({k:v for k,v in e.items() if k not in ('trajectory','decisions','actor_trace','force_trace')},flush=True)
        if len(episodes)!=len(plan['missions'])*len(methods):raise RuntimeError('Incomplete benchmark')
        save(True);finished=True
    except BaseException:traceback.print_exc();raise
    finally:close_app(app,a.headless,finished)
if __name__=='__main__':main()
