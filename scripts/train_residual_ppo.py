"""Single-environment residual PPO; SB3 stores residual actions/log probabilities."""
import argparse
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(); p.add_argument('--max-steps',type=int,default=1200); p.add_argument('--checkpoint',required=True); p.add_argument('--steps',type=int,default=100000); p.add_argument('--output',default='runs/residual_ppo'); p.add_argument('--scale',type=float,default=.2); p.add_argument('--seed',type=int,default=42); AppLauncher.add_app_launcher_args(p); args=p.parse_args(); args.enable_cameras=True
app=AppLauncher(args).app
try:
    import gymnasium as gym
    import numpy as np
    import torch
    from pathlib import Path
    from stable_baselines3 import PPO
    from warehouse_nav.models.policy import Policy
    from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
    from warehouse_nav.planning.astar import Grid
    from warehouse_nav.planning.dwa import Expert
    device=args.device; ck=torch.load(args.checkpoint,map_location=device); base=Policy(**ck['config']).to(device); base.load_state_dict(ck['model']); base.eval().requires_grad_(False)
    class Residual(gym.Env):
        def __init__(self):
            self.env=WarehouseNavEnv(device,not args.headless,max_steps=args.max_steps); self.grid=Grid(self.env.obstacles); self.action_space=gym.spaces.Box(-1,1,(2,),np.float32); self.observation_space=gym.spaces.Box(-np.inf,np.inf,(134,),np.float32)
        def features(self,obs):
            pose=self.env.pose(); path=self.path; self.index+=int(np.argmin(np.linalg.norm(path[self.index:]-pose[:2],axis=1))); j=self.index
            while j<len(path)-1 and np.linalg.norm(path[j]-pose[:2])<.8: j+=1
            dx,dy=path[j]-pose[:2]; c,s=np.cos(pose[2]),np.sin(pose[2]); state=np.array([c*dx+s*dy,-s*dx+c*dy,*obs['state'][2:]],np.float32)
            x=[torch.as_tensor(a,device=device).unsqueeze(0) for a in (obs['rgb'],obs['depth'],state)]
            with torch.no_grad():
                context=base.context(*x); self.command=base.sample(*x)[0,0].cpu().numpy()
            return np.concatenate([context[0,0].cpu().numpy(),state,self.command]).astype(np.float32)
        def reset(self,seed=None,options=None):
            super().reset(seed=seed); obs,_=self.env.reset(seed=seed); pose=self.env.pose(); self.env.goal,self.path=self.grid.sample_goal(pose[:2],self.np_random); self.index=0; self.env.prev=float(np.linalg.norm(self.env.goal-pose[:2])); return self.features(self.env._obs()),{}
        def step(self,action):
            command=np.clip(self.command+args.scale*action,-1,1); obs,r,done,trunc,info=self.env.step(command); return self.features(obs),r-.01*float(np.square(action).sum()),done,trunc,info
    env=Residual(); model=PPO('MlpPolicy',env,n_steps=256,batch_size=64,learning_rate=3e-4,seed=args.seed,device=device,verbose=1); Path(args.output).parent.mkdir(parents=True,exist_ok=True); model.learn(args.steps); model.save(args.output)
finally: app.close()
