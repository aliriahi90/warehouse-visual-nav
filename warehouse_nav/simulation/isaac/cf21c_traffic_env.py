"""Additive adaptation of the existing physical traffic backend for Phase21C."""
import numpy as np
from .traffic_env import TrafficEnv
from .sensors import scan_static
from warehouse_nav.counterfactual.dynamic_stress import actor_box

class CounterfactualTrafficEnv(TrafficEnv):
    def traffic_info(self):
        # Existing projected_box_extent returns XYZ, while planar LiDAR expects
        # (cx,cy,length,width). Only XY is passed here. Sensors not used by policy.
        static=scan_static(self.pose(),self.obstacles)
        return dict(static_lidar=static,lidar=scan_static(self.pose(),self.obstacles+[actor_box(self.actor_transform)]),
                    actor_xy=self.actor_xy.copy(),actor_velocity=self.actor_velocity.copy(),traffic_time=self.traffic_time,
                    max_tracking_error=self.max_tracking_error,max_nonterminal_tracking_error=self.max_nonterminal_tracking_error)
    def reset(self,*,seed=None,options=None):
        options=dict(options or {})
        if 'traffic' not in options:options['traffic']=self.pending_track
        obs,info=super().reset(seed=seed,options=options)
        self.actor_trace=[self.actor_transform.tolist()];self.force_trace=[]
        return obs,info
    def step(self,action):
        obs,r,d,t,i=super().step(action)
        self.actor_trace.append(self.actor_transform.tolist());self.force_trace.append(float(i['contact_force']))
        return obs,r,d,t,i
