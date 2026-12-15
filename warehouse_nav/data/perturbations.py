"""Controlled simulation-only command disturbances. Labels remain unmodified."""
from dataclasses import dataclass
import numpy as np
from warehouse_nav.planning.recovery import feasible

@dataclass
class PerturbationConfig:
    enabled:bool=True
    probability_per_episode:float=.30
    angular_action_noise_std:float=.15
    linear_action_noise_std:float=.10
    duration_steps:int=5
    min_clearance:float=1.
    recovery_steps:int=20

class PerturbationInjector:
    def __init__(self,config,seed):
        self.cfg=config;self.rng=np.random.default_rng(seed)
        self.selected=config.enabled and self.rng.random()<config.probability_per_episode
        self.start=int(self.rng.integers(30,150));self.remaining=0;self.after=0;self.triggered=False
    def apply(self,expert,step,scan,velocity,allow=True):
        action=np.asarray(expert,np.float32)
        if self.selected and not self.triggered and allow and step>=self.start and min(scan)>self.cfg.min_clearance and action[0]>.15:
            self.triggered=True;self.remaining=self.cfg.duration_steps
            self.noise=self.rng.normal(0,[self.cfg.linear_action_noise_std,self.cfg.angular_action_noise_std])
        if self.remaining:
            candidate=np.clip(action+self.noise,[-0.,-1.],[1.,1.]).astype(np.float32)
            if allow and min(scan)>self.cfg.min_clearance and feasible(candidate,scan,velocity):
                self.remaining-=1
                if not self.remaining:self.after=self.cfg.recovery_steps
                return candidate,"perturbation"
            self.remaining=0;self.after=self.cfg.recovery_steps
        if self.after:
            self.after-=1;return action,"recovery"
        return action,"normal"
