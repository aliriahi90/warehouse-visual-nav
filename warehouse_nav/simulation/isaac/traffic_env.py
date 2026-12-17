"""Collision-enabled dynamic traffic; the robot's original physics is unchanged."""
import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject,RigidObjectCfg
from .navigation_env import WarehouseNavEnv
from .controller import wheel_targets
from .sensors import scan_static,make_sensors
from warehouse_nav.simulation.dynamic_traffic import ACTOR_SIDE,ACTOR_HEIGHT,Track
from warehouse_nav.simulation.traffic_motion import ACTOR_MASS,velocity_command,projected_box_extent

class TrafficEnv(WarehouseNavEnv):
    PHYSICS_DT=1/60
    CONTROL_DT=.1
    ACTOR_Z=ACTOR_HEIGHT/2+.025
    ACTOR_MODEL="dynamic-bounded-velocity-v2"

    def __init__(self,device="cuda:0",*args,annotations=False,actor_color=(.9,.18,.08),**kwargs):
        self.annotations=bool(annotations);self.actor_color=tuple(map(float,actor_color))
        if len(self.actor_color)!=3 or not np.isfinite(self.actor_color).all() or not all(0<=v<=1 for v in self.actor_color):raise ValueError("Invalid actor RGB")
        self.track=None;self.traffic_time=0.;self.freeze_traffic=True
        print(f"[traffic] Constructing {device} PhysX scene with velocity-controlled actor...",flush=True)
        super().__init__(device,*args,**kwargs)
        print("[traffic] Scene and sensor initialization complete.",flush=True)
        self.actor_transform=self._read_actor()
        self.actor_xy=self.actor_transform[:2].copy()
        self.actor_velocity=np.zeros(2)
        self.max_tracking_error=0.
        self.max_nonterminal_tracking_error=0.

    def _make_sensors(self):
        return make_sensors(self.annotations)

    def _spawn_extra_assets(self):
        self.actor=RigidObject(RigidObjectCfg(
            prim_path="/World/TrafficActor",
            spawn=sim_utils.CuboidCfg(
                size=(ACTOR_SIDE,ACTOR_SIDE,ACTOR_HEIGHT),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    kinematic_enabled=False,disable_gravity=True,
                    linear_damping=0.,angular_damping=0.),
                mass_props=sim_utils.MassPropertiesCfg(mass=ACTOR_MASS),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                semantic_tags=[("class","traffic_actor")] if self.annotations else None,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=self.actor_color)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.,8.65,self.ACTOR_Z))))

    def _read_actor(self):
        # Raw PhysX transforms: xyz followed by xyzw.
        return self.actor.root_physx_view.get_transforms()[0].detach().cpu().numpy().astype(float,copy=True)

    def _drive_actor(self,xy):
        current=self._read_actor()
        command=velocity_command(current,xy,self.ACTOR_Z,self.PHYSICS_DT,self.track.speed)
        self.actor.write_root_velocity_to_sim(torch.as_tensor(command,device=self.sim.device).unsqueeze(0))

    def reset(self,*,seed=None,options=None):
        options=dict(options or {})
        track=options.pop("traffic",None)
        if not isinstance(track,Track):raise ValueError("TrafficEnv reset requires a Track")
        self.track=track;self.traffic_time=0.;self.freeze_traffic=True
        self.max_tracking_error=0.;self.max_nonterminal_tracking_error=0.
        # Pose reset only between episodes; never teleport during a rollout.
        xy=track.position(0)
        pose=torch.tensor([[*xy,self.ACTOR_Z,1.,0.,0.,0.]],dtype=torch.float32,device=self.sim.device)
        print("[traffic] Resetting actor pose and velocity...",flush=True)
        self.actor.write_root_pose_to_sim(pose)
        self.actor.write_root_velocity_to_sim(torch.zeros((1,6),device=self.sim.device))
        self.actor.reset()
        print("[traffic] Warming up robot, actor and camera...",flush=True)
        obs,info=super().reset(seed=seed,options=options)
        self.actor_transform=self._read_actor()
        self.actor_xy=self.actor_transform[:2].copy()
        self.actor_velocity=np.zeros(2)
        self._validate_tracking(False)
        self.freeze_traffic=False
        print("[traffic] Reset and actor tracking check complete.",flush=True)
        return obs,self.traffic_info()

    def _validate_tracking(self,terminal_collision):
        error=float(np.linalg.norm(self.actor_transform[:3]-np.r_[self.track.position(self.traffic_time),self.ACTOR_Z]))
        if not np.isfinite(error):raise RuntimeError("Non-finite actor tracking error")
        self.max_tracking_error=max(self.max_tracking_error,error)
        # A terminal, measured collision may physically move the actor.
        # Keep that measurement rather than invalidating or erasing the collision.
        if not terminal_collision:
            self.max_nonterminal_tracking_error=max(self.max_nonterminal_tracking_error,error)
            if error>.08:
                raise RuntimeError(f"Physical actor tracking error {error:.3f}m without terminal collision; refusing invalid rollout")

    def _tick(self,v,w):
        target=torch.tensor(wheel_targets(v,w),device=self.sim.device).unsqueeze(0)
        self.robot.set_joint_velocity_target(target,joint_ids=self.ids)
        peak=0.
        for i in range(6):
            if not self.freeze_traffic:self.traffic_time+=self.PHYSICS_DT
            self._drive_actor(self.track.position(self.traffic_time))
            self.robot.write_data_to_sim()
            self.sim.step(render=self.render_gui or i==5)
            self.robot.update(self.PHYSICS_DT);self.contact.update(self.PHYSICS_DT);self.camera.update(self.PHYSICS_DT)
            self.actor.update(self.PHYSICS_DT)
            peak=max(peak,float(self.contact.data.net_forces_w.norm(dim=-1).max()))
        return peak

    def traffic_info(self):
        pose=self.pose()
        static=scan_static(pose,self.obstacles)
        extent=projected_box_extent(self.actor_transform,ACTOR_SIDE,ACTOR_HEIGHT)
        moving=[(*self.actor_xy,*extent)]
        return dict(static_lidar=static,lidar=scan_static(pose,self.obstacles+moving),
                    actor_xy=self.actor_xy.copy(),actor_velocity=self.actor_velocity.copy(),
                    traffic_time=self.traffic_time,max_tracking_error=self.max_tracking_error,
                    max_nonterminal_tracking_error=self.max_nonterminal_tracking_error)

    def step(self,action):
        previous=self.actor_xy.copy()
        obs,reward,done,trunc,info=super().step(action)
        self.actor_transform=self._read_actor()
        self.actor_xy=self.actor_transform[:2].copy()
        self.actor_velocity=(self.actor_xy-previous)/self.CONTROL_DT
        self._validate_tracking(done and info["collision"])
        info.update(self.traffic_info())
        return obs,reward,done,trunc,info
