"""Physical scripted kinematic traffic in Isaac Lab; measurements are privileged proxies."""
import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject,RigidObjectCfg
from .navigation_env import WarehouseNavEnv
from .controller import wheel_targets
from .sensors import scan_static
from warehouse_nav.simulation.dynamic_traffic import ACTOR_SIDE,ACTOR_HEIGHT,Track

class TrafficEnv(WarehouseNavEnv):
    PHYSICS_DT=1/60
    CONTROL_DT=.1

    def __init__(self,*args,**kwargs):
        self.track=None;self.traffic_time=0.;self.freeze_traffic=True
        super().__init__(*args,**kwargs)
        self.actor_indices=torch.zeros(1,dtype=torch.int32,device=self.sim.device)
        view=self.actor.root_physx_view
        if not callable(getattr(view,"set_kinematic_targets",None)):
            raise RuntimeError("Isaac physics backend lacks set_kinematic_targets; no teleport fallback.")
        self.actor_xy=self._read_actor()
        self.actor_velocity=np.zeros(2)
        self.max_tracking_error=0.

    def _spawn_extra_assets(self):
        self.actor=RigidObject(RigidObjectCfg(
            prim_path="/World/TrafficActor",
            spawn=sim_utils.CuboidCfg(
                size=(ACTOR_SIDE,ACTOR_SIDE,ACTOR_HEIGHT),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True,disable_gravity=True),
                mass_props=sim_utils.MassPropertiesCfg(mass=50.),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.9,.18,.08))),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.,8.65,ACTOR_HEIGHT/2+.025))))

    def _target(self,xy):
        # Tensor view expects x,y,z,qx,qy,qz,qw in world coordinates.
        return torch.tensor([[float(xy[0]),float(xy[1]),ACTOR_HEIGHT/2+.025,0.,0.,0.,1.]],
                            dtype=torch.float32,device=self.sim.device)

    def _read_actor(self):
        transforms=self.actor.root_physx_view.get_transforms()
        return transforms[0,:2].detach().cpu().numpy().astype(float,copy=True)

    def _kinematic_target(self,xy):
        self.actor.root_physx_view.set_kinematic_targets(self._target(xy),self.actor_indices)

    def reset(self,*,seed=None,options=None):
        options=dict(options or {})
        track=options.pop("traffic",None)
        if not isinstance(track,Track):raise ValueError("TrafficEnv reset requires a Track")
        self.track=track;self.traffic_time=0.;self.freeze_traffic=True
        self.max_tracking_error=0.
        # Reset teleport is allowed only before warm-up, not during rollout.
        pose=self._target(track.position(0))
        # Isaac Lab high-level pose API expects w,x,y,z.
        pose=pose[:,[0,1,2,6,3,4,5]]
        self.actor.write_root_pose_to_sim(pose)
        self.actor.reset()
        self._kinematic_target(track.position(0))
        obs,info=super().reset(seed=seed,options=options)
        self.actor_xy=self._read_actor()
        self.actor_velocity=np.zeros(2)
        self._validate_tracking()
        self.freeze_traffic=False
        return obs,self.traffic_info()

    def _validate_tracking(self):
        error=float(np.linalg.norm(self.actor_xy-self.track.position(self.traffic_time)))
        self.max_tracking_error=max(self.max_tracking_error,error)
        if not np.isfinite(error) or error>.08:
            raise RuntimeError(f"Physical actor tracking error {error:.3f}m; refusing invalid rollout")

    def _tick(self,v,w):
        target=torch.tensor(wheel_targets(v,w),device=self.sim.device).unsqueeze(0)
        self.robot.set_joint_velocity_target(target,joint_ids=self.ids)
        peak=0.
        for i in range(6):
            if not self.freeze_traffic:self.traffic_time+=self.PHYSICS_DT
            self._kinematic_target(self.track.position(self.traffic_time))
            self.robot.write_data_to_sim()
            self.sim.step(render=self.render_gui or i==5)
            self.robot.update(self.PHYSICS_DT);self.contact.update(self.PHYSICS_DT);self.camera.update(self.PHYSICS_DT)
            self.actor.update(self.PHYSICS_DT)
            peak=max(peak,float(self.contact.data.net_forces_w.norm(dim=-1).max()))
        return peak

    def traffic_info(self):
        pose=self.pose()
        static=scan_static(pose,self.obstacles)
        moving=[(*self.actor_xy,ACTOR_SIDE,ACTOR_SIDE)]
        return dict(static_lidar=static,lidar=scan_static(pose,self.obstacles+moving),
                    actor_xy=self.actor_xy.copy(),actor_velocity=self.actor_velocity.copy(),
                    traffic_time=self.traffic_time,max_tracking_error=self.max_tracking_error)

    def step(self,action):
        previous=self.actor_xy.copy()
        obs,reward,done,trunc,info=super().step(action)
        self.actor_xy=self._read_actor()
        self.actor_velocity=(self.actor_xy-previous)/self.CONTROL_DT
        self._validate_tracking()
        info.update(self.traffic_info())
        return obs,reward,done,trunc,info
