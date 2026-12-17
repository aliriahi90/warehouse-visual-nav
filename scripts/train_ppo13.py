"""Matched PPO actor initialization with fixed frozen features and action rate."""
import argparse
from pathlib import Path
from isaaclab.app import AppLauncher
from scripts.traffic_shutdown import close_app
from warehouse_nav.simulation.scene_spec import add_scene_args,scene_from_args,sample_scene_scenario
from warehouse_nav.rl.ppo13_common import VERSION,MODES,ARCH,checkpoint_steps,atomic_json,sha256,init_metadata_valid


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoder",required=True);p.add_argument("--actor-init",required=True)
    p.add_argument("--mode",choices=MODES,required=True);p.add_argument("--output-dir",required=True)
    p.add_argument("--steps",type=int,default=8192);p.add_argument("--checkpoint-every",type=int,default=2048)
    p.add_argument("--n-steps",type=int,default=256);p.add_argument("--batch",type=int,default=64)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--scenario-seed",type=int,default=58000)
    p.add_argument("--scenario-count",type=int,default=100);p.add_argument("--max-steps",type=int,default=1200)
    p.add_argument("--scale",type=float,default=.2);p.add_argument("--config",default="configs/collection_v3.yaml")
    p.add_argument("--clearance-weight",type=float,default=.05);p.add_argument("--smoothness-weight",type=float,default=.01)
    p.add_argument("--rack-usd")
    add_scene_args(p);AppLauncher.add_app_launcher_args(p);a=p.parse_args()
    checkpoints=checkpoint_steps(a.steps,a.checkpoint_every,a.n_steps)
    if min(a.batch,a.scenario_count,a.max_steps)<1 or a.n_steps%a.batch or a.batch<2 or not 0<a.scale<=1 or min(a.clearance_weight,a.smoothness_weight)<0:
        p.error("Invalid PPO budget or reward")
    scene=scene_from_args(a)
    out=Path(a.output_dir)
    if out.exists():raise FileExistsError(out)
    a.enable_cameras=True;app=AppLauncher(a).app;success=False
    try:
        import time
        import numpy as np
        import torch
        import gymnasium as gym
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.callbacks import BaseCallback
        from warehouse_nav.rl.ppo13 import FrozenContext,ActorBundle,assign_actor
        from warehouse_nav.rl.common import shaped_reward
        from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
        from warehouse_nav.data.v3_config import read_config
        from warehouse_nav.data.scenario_sampler import schedule
        from warehouse_nav.planning.dwa import Expert
        cfg=read_config(a.config)
        if cfg["control_hz"]!=10:raise ValueError("Phase13 expects 10 Hz")
        encoder=FrozenContext(a.encoder,a.device);bundle=ActorBundle(a.actor_init,encoder)
        init_metadata_valid(bundle.meta,encoder.sha,a.seed)
        names=schedule(cfg["scenario_sampling"],a.scenario_count,a.scenario_seed)
        scenarios=[sample_scene_scenario(scene,a.scenario_seed+i,name,cfg["initialization"],a.challenge_only) for i,name in enumerate(names)]
        sim=WarehouseNavEnv(a.device,not a.headless,a.rack_usd,max_steps=a.max_steps,scene_spec=scene)
        out.mkdir(parents=True)
        metadata=dict(version=VERSION,mode=a.mode,scale=a.scale,encoder_sha256=encoder.sha,actor_init_sha256=bundle.sha,
            feature_dim=encoder.dim,seed=a.seed,steps=a.steps,checkpoint_steps=checkpoints,n_steps=a.n_steps,batch=a.batch,
            scenario_seed=a.scenario_seed,scenario_count=a.scenario_count,max_steps=a.max_steps,scene=scene.metadata(),
            challenge_only=a.challenge_only,config_sha256=sha256(a.config),config=cfg,rack_usd=a.rack_usd,
            clearance_weight=a.clearance_weight,smoothness_weight=a.smoothness_weight,arch=ARCH,log_std_init=-1.5,
            learning_rate=3e-4,gamma=.99,gae_lambda=.95,n_epochs=10,encoder_config=encoder.config,actor_init=str(a.actor_init),
            scenario_pool=[dict(seed=a.scenario_seed+i,name=names[i],start=[*s.start.tolist(),s.yaw],goal=s.goal.tolist(),path=s.path.tolist())
                            for i,s in enumerate(scenarios)])
        atomic_json(out/"training_plan.json",metadata)
        class ControlEnv(gym.Env):
            def __init__(self):
                self.action_space=gym.spaces.Box(-1.,1.,(2,),np.float32)
                self.observation_space=gym.spaces.Box(-10.,10.,(encoder.dim,),np.float32)
                self.episode_index=0
            def reset(self,seed=None,options=None):
                super().reset(seed=seed)
                i=self.episode_index%len(scenarios);s=scenarios[i];self.episode_index+=1
                obs,_=sim.reset(seed=a.scenario_seed+i,options={"start":[*s.start,s.yaw],"goal":s.goal})
                self.tracker=Expert(s.path);self.previous=np.zeros(2,np.float32);encoder.reset()
                self.f=bundle.features(encoder.observation(obs,sim.pose(),self.tracker))
                return self.f,{}
            def step(self,action):
                command=bundle.command(self.f,action,a.mode,a.scale)
                obs,r,done,trunc,info=sim.step(command)
                reward=shaped_reward(r,command,self.previous,np.min(info["lidar"]),a.clearance_weight,a.smoothness_weight)
                self.previous=command
                self.f=bundle.features(encoder.observation(obs,info["pose"],self.tracker))
                outcome=("collision" if info["collision"] else "success") if done else ("timeout" if trunc else "running")
                return self.f,reward,done,trunc,dict(outcome=outcome)
        env=Monitor(ControlEnv(),filename=str(out/"train.monitor.csv"),info_keywords=("outcome",))
        model=PPO("MlpPolicy",env,n_steps=a.n_steps,batch_size=a.batch,learning_rate=3e-4,
            gamma=.99,gae_lambda=.95,n_epochs=10,seed=a.seed,device="cpu",
            policy_kwargs=dict(net_arch=dict(pi=ARCH,vf=ARCH),log_std_init=-1.5),verbose=1)
        # Both direct arms share original random initialization; only warm gets
        # supervised actor weights. Residual uses zero mean and a fixed BC base.
        state=bundle.warm if a.mode=="warm" else bundle.random
        assign_actor(model.policy,state,a.mode,encoder.dim)
        # Numerical sanity gate: warm/zero residual deterministic commands
        # exactly reproduce the supervised actor on a fixed normalized input.
        probe=np.linspace(-1,1,encoder.dim,dtype=np.float32)
        proposal,_=model.predict(probe,deterministic=True)
        if a.mode!="scratch":
            np.testing.assert_allclose(bundle.command(probe,proposal,a.mode,a.scale),bundle.base.clipped(probe),atol=2e-6,rtol=0)
        class Progress(BaseCallback):
            def _on_step(self):return bool(app.is_running())
            def _on_rollout_end(self):print(f"Collected {self.num_timesteps}/{a.steps} transitions",flush=True)
        started=time.perf_counter()
        records=[]
        for target in checkpoints:
            if target:
                # learn() returns AFTER the PPO optimizer update. Do not save
                # from on_rollout_end (which precedes the update).
                delta=target-model.num_timesteps
                model.learn(total_timesteps=delta,reset_num_timesteps=False,callback=Progress())
            if model.num_timesteps!=target:raise RuntimeError(f"Interrupted before {target}")
            path=out/f"step_{target:08d}.zip";model.save(str(path))
            record=dict(metadata,actual_steps=target,wall_seconds=time.perf_counter()-started,checkpoint_sha256=sha256(path))
            atomic_json(path.with_suffix(".meta.json"),record)
            records.append(dict(step=target,checkpoint=path.name,sha256=record["checkpoint_sha256"],wall_seconds=record["wall_seconds"]))
            print(f"Post-update checkpoint committed: {path}",flush=True)
        atomic_json(out/"complete.json",dict(version=VERSION,actual_steps=model.num_timesteps,records=records))
        env.close();success=True
    except BaseException:
        import traceback;traceback.print_exc();raise
    finally:close_app(app,a.headless,success)

if __name__=="__main__":main()
