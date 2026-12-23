"""Phase20C matched reward sensitivity; fresh fixed-budget training."""
import argparse,time,traceback
from pathlib import Path
import numpy as np
from warehouse_nav.rl.cf20 import (PARAMETERS,add_common_args,validate_inputs,FrozenBase,policy_hash,aggregate,balanced_missions)
from warehouse_nav.rl.cf20c import (MODES,PROTOCOL,OBJECTIVES,TRAIN_SEEDS,tag_metadata,SensitivityCore)
from warehouse_nav.rl.ppo13_common import atomic_json,sha256
from scripts.traffic_shutdown import close_app

def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__);add_common_args(p)
    p.add_argument('--audit-plan',required=True,help='Existing validated hard development plan for scene-level audit')
    p.add_argument('--mode',choices=MODES,required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--steps',type=int,default=8192);p.add_argument('--n-steps',type=int,default=128)
    p.add_argument('--batch',type=int,default=64);p.add_argument('--seed',type=int,default=42)
    AppLauncher.add_app_launcher_args(p);a=p.parse_args()
    if min(a.steps,a.n_steps,a.batch)<2 or a.steps%a.n_steps or a.n_steps%a.batch:p.error('Use exact rollout and batch multiples')
    out=Path(a.output_dir)
    if out.exists():raise FileExistsError(out)
    plan,specs,meta=validate_inputs(a,training=True)
    meta=tag_metadata(meta)
    if meta['mission_seeds']!=TRAIN_SEEDS:raise ValueError('Use the original 24-mission training plan')
    spec=specs['clutter'];schedule=balanced_missions(plan['missions'])
    a.enable_cameras=True;app=AppLauncher(a).app;finished=False
    try:
        import gymnasium as gym
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback
        from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
        base=FrozenBase(a,meta)
        sim=WarehouseNavEnv(a.device,not a.headless,max_steps=PARAMETERS['max_steps'],scene_spec=spec)
        core=SensitivityCore(sim,base,spec,a.mode)
        out.mkdir(parents=True)
        class ControlEnv(gym.Env):
            def __init__(self):
                self.action_space=gym.spaces.Box(-1.,1.,(2,),dtype=np.float32)
                self.observation_space=gym.spaces.Box(-10.,10.,(core.dim,),dtype=np.float32)
                self.index=0
            def reset(self,seed=None,options=None):
                super().reset(seed=seed)
                m=schedule[self.index%len(schedule)];self.index+=1
                return core.reset(m),{}
            def step(self,action):
                obs,r,done,trunc,row=core.step(action);info=dict(row)
                if done or trunc:
                    e=core.episode();info['episode_metrics']={k:v for k,v in e.items() if k not in ('trajectory','decisions')}
                return obs,r,done,trunc,info
        env=ControlEnv()
        h=PARAMETERS;model=PPO('MlpPolicy',env,n_steps=a.n_steps,batch_size=a.batch,learning_rate=h['lr'],
            gamma=h['gamma'],gae_lambda=h['gae_lambda'],n_epochs=h['n_epochs'],clip_range=h['clip_range'],
            ent_coef=h['ent_coef'],vf_coef=h['vf_coef'],max_grad_norm=h['max_grad_norm'],seed=a.seed,device='cpu',
            policy_kwargs=dict(net_arch=dict(pi=h['architecture'],vf=h['architecture']),log_std_init=h['log_std_init']),verbose=1)
        with torch.no_grad():
            model.policy.action_net.weight.zero_();model.policy.action_net.bias.zero_()
        probe=np.linspace(-1,1,core.dim,dtype=np.float32)
        np.testing.assert_allclose(model.predict(probe,deterministic=True)[0],np.zeros(2),atol=1e-7)
        meta.update(mode=a.mode,objective_weights=OBJECTIVES[a.mode],seed=a.seed,steps=a.steps,n_steps=a.n_steps,batch=a.batch,feature_dim=core.dim,
                    initial_policy_sha256=policy_hash(model.policy),scene=spec.metadata(),condition='clutter',
                    reset_order='cycle fixed round-robin target-box schedule; no reseeding PPO per episode',
                    reset_sequence=[m['seed'] for m in schedule],
                    version_torch=str(torch.__version__),version_sb3=__import__('stable_baselines3').__version__)
        atomic_json(out/'training_plan.json',meta)
        started=time.perf_counter();rollouts=[];episodes=[];rows=[];all_rows=[]
        class Progress(BaseCallback):
            def _on_step(self):
                info=dict(self.locals['infos'][0]);e=info.pop('episode_metrics',None)
                # SB3 adds terminal_observation and TimeLimit.truncated; retain only scalar/list controller diagnostics.
                info.pop('terminal_observation',None);info.pop('TimeLimit.truncated',None)
                rows.append(info);all_rows.append(info)
                if e is not None:episodes.append(e)
                return bool(app.is_running())
            def _on_rollout_end(self):
                report=dict(step=int(self.num_timesteps),**aggregate(rows),completed_episodes=len(episodes))
                rollouts.append(report)
                atomic_json(out/'progress.json',dict(complete=False,rollouts=rollouts,episodes=episodes))
                print('Rollout',report,flush=True);rows.clear()
        model.learn(total_timesteps=a.steps,callback=Progress())
        if model.num_timesteps!=a.steps or len(all_rows)!=a.steps:raise RuntimeError('Incomplete PPO training')
        path=out/'model.zip';model.save(str(path))
        # Save AFTER final optimizer update; report exact sampled transitions.
        with (out/'transitions.jsonl').open('x',encoding='utf8') as f:
            import json
            for row in all_rows:f.write(json.dumps(row,allow_nan=False)+'\n')
        result=dict(protocol=PROTOCOL,complete=True,metadata=meta,actual_steps=int(model.num_timesteps),
                    final_policy_sha256=policy_hash(model.policy),checkpoint_sha256=sha256(path),
                    wall_seconds=time.perf_counter()-started,rollouts=rollouts,episodes=episodes,summary=aggregate(all_rows))
        atomic_json(out/'complete.json',result)
        print('TRAINING COMPLETE',result['summary'],flush=True)
        model.get_env().close();finished=True
    except BaseException:
        traceback.print_exc();raise
    finally:close_app(app,a.headless,finished)
if __name__=='__main__':main()
