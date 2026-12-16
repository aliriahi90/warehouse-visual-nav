"""Equal-budget PPO control parameterization ablation on frozen BC features."""
import argparse
from isaaclab.app import AppLauncher
from warehouse_nav.simulation.scene_spec import add_scene_args,scene_from_args,sample_scene_scenario

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True);p.add_argument("--output",required=True)
    p.add_argument("--mode",choices=["residual","direct"],default="residual");p.add_argument("--scale",type=float,default=.2)
    p.add_argument("--steps",type=int,default=4096);p.add_argument("--n-steps",type=int,default=256);p.add_argument("--batch",type=int,default=64)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--scenario-seed",type=int,default=3000)
    p.add_argument("--scenario-count",type=int,default=100);p.add_argument("--max-steps",type=int,default=1200)
    p.add_argument("--config",default="configs/collection_v3.yaml");p.add_argument("--rack-usd")
    p.add_argument("--clearance-weight",type=float,default=.05);p.add_argument("--smoothness-weight",type=float,default=.01)
    add_scene_args(p);AppLauncher.add_app_launcher_args(p);a=p.parse_args()
    if min(a.steps,a.n_steps,a.batch,a.scenario_count,a.max_steps)<1 or a.steps%a.n_steps or a.n_steps%a.batch:
        p.error("steps must be a positive multiple of n-steps; n-steps a multiple of batch")
    if not 0<a.scale<=1 or min(a.clearance_weight,a.smoothness_weight)<0:p.error("Invalid scale or reward weight")
    scene=scene_from_args(a);a.enable_cameras=True;app=AppLauncher(a).app
    try:
        import json,time
        import numpy as np,torch,gymnasium as gym
        from pathlib import Path
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.callbacks import BaseCallback
        from warehouse_nav.rl.residual import FrozenBC
        from warehouse_nav.rl.common import compose_action,shaped_reward
        from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
        from warehouse_nav.data.v3_config import read_config
        from warehouse_nav.data.scenario_sampler import schedule
        from warehouse_nav.planning.dwa import Expert
        cfg=read_config(a.config);init=cfg["initialization"]
        base=FrozenBC(a.checkpoint,a.device)
        names=schedule(cfg["scenario_sampling"],a.scenario_count,a.scenario_seed)
        # Precompute and freeze the scenario pool; sample without policy dependence.
        scenarios=[sample_scene_scenario(scene,a.scenario_seed+i,name,init,a.challenge_only) for i,name in enumerate(names)]
        sim=WarehouseNavEnv(a.device,not a.headless,a.rack_usd,max_steps=a.max_steps,scene_spec=scene)
        out=Path(a.output)
        if out.suffix!=".zip":out=Path(str(out)+".zip")
        out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists():raise FileExistsError("Choose a fresh output path")
        class ControlEnv(gym.Env):
            def __init__(self):
                self.action_space=gym.spaces.Box(-1.,1.,(2,),np.float32)
                self.observation_space=gym.spaces.Box(-np.inf,np.inf,(base.dim,),np.float32)
                self.episode_index=0
            def reset(self,seed=None,options=None):
                super().reset(seed=seed)
                i=self.episode_index%len(scenarios);s=scenarios[i];self.episode_index+=1
                obs,_=sim.reset(seed=a.scenario_seed+i,options={"start":[*s.start,s.yaw],"goal":s.goal})
                self.tracker=Expert(s.path);self.previous=np.zeros(2,np.float32)
                f,self.command=base.features(obs,sim.pose(),self.tracker)
                return f,{}
            def step(self,action):
                command=compose_action(self.command,action,a.mode,a.scale)
                obs,r,done,trunc,info=sim.step(command)
                reward=shaped_reward(r,command,self.previous,np.min(info["lidar"]),a.clearance_weight,a.smoothness_weight)
                self.previous=command
                f,self.command=base.features(obs,info["pose"],self.tracker)
                outcome=("collision" if info["collision"] else "success") if done else ("timeout" if trunc else "running")
                return f,reward,done,trunc,dict(outcome=outcome)
        env=Monitor(ControlEnv(),filename=str(out.with_suffix(".monitor.csv")),info_keywords=("outcome",))
        # Identical MLP and observation input for direct/residual comparisons.
        # Zero initial mean yields base command for residual, zero for direct.
        model=PPO("MlpPolicy",env,n_steps=a.n_steps,batch_size=a.batch,learning_rate=3e-4,
                  gamma=.99,gae_lambda=.95,n_epochs=10,seed=a.seed,device="cpu",
                  policy_kwargs=dict(net_arch=dict(pi=[128,128],vf=[128,128]),log_std_init=-1.5),verbose=1)
        with torch.no_grad():
            model.policy.action_net.weight.zero_();model.policy.action_net.bias.zero_()
        metadata=dict(version="residual-ppo-v2",mode=a.mode,scale=a.scale,base_checkpoint=str(a.checkpoint),base_sha256=base.sha,
            base_config=base.config,feature_dim=base.dim,steps=a.steps,n_steps=a.n_steps,batch=a.batch,seed=a.seed,
            scenario_seed=a.scenario_seed,scenario_count=a.scenario_count,max_steps=a.max_steps,
            scene=scene.metadata(),challenge_only=a.challenge_only,clearance_weight=a.clearance_weight,
            smoothness_weight=a.smoothness_weight,config=cfg,rack_usd=a.rack_usd,
            scenario_pool=[dict(seed=a.scenario_seed+i,name=s.name,start=[*s.start.tolist(),s.yaw],goal=s.goal.tolist(),path=s.path.tolist()) for i,s in enumerate(scenarios)])
        out.with_suffix(".meta.json").write_text(json.dumps(metadata,indent=2))
        class Progress(BaseCallback):
            def _on_step(self):
                return bool(app.is_running())
            def _on_rollout_end(self):
                print(f"Rollout complete: {self.num_timesteps}/{a.steps}",flush=True)
        print(f"Training {a.mode} PPO: {a.steps} transitions, feature dim {base.dim}",flush=True)
        started=time.perf_counter();model.learn(total_timesteps=a.steps,callback=Progress())
        model.save(str(out));metadata.update(actual_steps=int(model.num_timesteps),wall_seconds=time.perf_counter()-started)
        out.with_suffix(".meta.json").write_text(json.dumps(metadata,indent=2))
        print(f"Saved {out}",flush=True)
        env.close()
    finally:app.close()
if __name__=="__main__":main()
