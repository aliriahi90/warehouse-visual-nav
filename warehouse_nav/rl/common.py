"""Simulation-only PPO control and shared reward; pure numpy."""
import numpy as np

def compose_action(base,policy_action,mode="residual",scale=.2):
    base=np.asarray(base,dtype=np.float32);a=np.asarray(policy_action,dtype=np.float32)
    if base.shape!=(2,) or a.shape!=(2,) or not np.isfinite(base).all() or not np.isfinite(a).all():
        raise ValueError("Invalid action")
    a=np.clip(a,-1.,1.)
    if mode=="residual":
        if not 0<scale<=1:raise ValueError("Invalid residual scale")
        a=base+scale*a
    elif mode!="direct":raise ValueError("Unknown PPO mode")
    return np.clip(a,-1.,1.).astype(np.float32)

def shaped_reward(env_reward,command,previous,minimum_scan,clearance_weight=.05,smoothness_weight=.01):
    # Same actual-command penalty for either control parameterization.
    # Static scan is privileged only for training reward, not deployment input.
    risk=max(0.,(.70-float(minimum_scan))/.70)
    smooth=float(np.square(np.asarray(command)-np.asarray(previous)).sum())
    return float(env_reward-clearance_weight*risk-smoothness_weight*smooth)
