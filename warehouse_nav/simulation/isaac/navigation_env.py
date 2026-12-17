"""Single-world Gymnasium adapter. Launch AppLauncher before importing."""
import gymnasium as gym
import numpy as np
import torch
import isaaclab.sim as sim_utils
from .warehouse_scene import build_warehouse
from .robot import spawn_robot
from .controller import wheel_targets
from .sensors import make_sensors, scan_static
from warehouse_nav.simulation.scene_spec import SceneSpec

class WarehouseNavEnv(gym.Env):
    def __init__(self, device='cuda:0', render=False, rack_usd=None, max_steps=1200, scene_spec=None):
        self.sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1/60,device=device))
        self.render_gui=render
        self.max_steps=int(max_steps)
        if self.max_steps<1: raise ValueError("max_steps must be positive")
        self.scene_spec=scene_spec or SceneSpec()
        self.racks=build_warehouse(rack_usd=rack_usd,scene_spec=self.scene_spec)
        self.obstacles=self.scene_spec.actual()
        self.planning_obstacles=self.scene_spec.planning()
        self.robot=spawn_robot(); self.camera,self.contact=self._make_sensors()
        self._spawn_extra_assets()
        self.sim.set_camera_view(eye=(24,24,25),target=(0,0,0)); self.sim.reset()
        self.ids=[self.robot.find_joints(n)[0][0] for n in ['left_wheel_joint','right_wheel_joint']]
        self.action_space=gym.spaces.Box(-1,1,(2,),np.float32)
        self.observation_space=gym.spaces.Dict({'rgb':gym.spaces.Box(0,255,(224,224,3),np.uint8),'depth':gym.spaces.Box(0,20,(224,224,1),np.float32),'state':gym.spaces.Box(-np.inf,np.inf,(4,),np.float32)})
        self.goal=np.array([-12.,5.]); self.steps=0
    def _make_sensors(self):
        return make_sensors()
    def _spawn_extra_assets(self):
        """Optional extension hook, called before the first simulation reset."""
        pass
    def pose(self):
        p=self.robot.data.root_pos_w[0].cpu().numpy(); w,x,y,z=self.robot.data.root_quat_w[0].cpu().numpy()
        return np.array([p[0],p[1],np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))])
    def _tick(self, v,w):
        target=torch.tensor(wheel_targets(v,w),device=self.sim.device).unsqueeze(0)
        self.robot.set_joint_velocity_target(target,joint_ids=self.ids)
        peak=0.
        for i in range(6):
            self.robot.write_data_to_sim(); self.sim.step(render=self.render_gui or i==5)
            self.robot.update(1/60); self.contact.update(1/60); self.camera.update(1/60)
            peak=max(peak,float(self.contact.data.net_forces_w.norm(dim=-1).max()))
        return peak
    def _obs(self):
        p=self.pose(); dx,dy=self.goal-p[:2]; c,s=np.cos(p[2]),np.sin(p[2]); data=self.camera.data.output
        rgb=data['rgb'][0,:,:,:3].cpu().numpy().astype(np.uint8)
        depth=np.nan_to_num(data['distance_to_image_plane'][0].cpu().numpy(),nan=20,posinf=20,neginf=20).clip(0,20).astype(np.float32)
        state=np.array([c*dx+s*dy,-s*dx+c*dy,float(self.robot.data.root_lin_vel_b[0,0]),float(self.robot.data.root_ang_vel_b[0,2])],np.float32)
        return {'rgb':rgb,'depth':depth,'state':state}
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed); self.steps=0
        root=self.robot.data.default_root_state.clone()
        options=options or {}
        if "goal" in options:
            self.goal=np.asarray(options["goal"],dtype=float).copy()
        if "start" in options:
            x,y,yaw=np.asarray(options["start"],dtype=float)
            if not np.isfinite([x,y,yaw]).all(): raise ValueError("Invalid start pose")
            if any(abs(x-cx)<=l/2+.43 and abs(y-cy)<=w/2+.43 for cx,cy,l,w in self.obstacles):
                raise ValueError("Start too close to obstacle")
            root[0,0:2]=root.new_tensor([x,y])
            root[0,3:7]=root.new_tensor([np.cos(yaw/2),0.,0.,np.sin(yaw/2)])
            root[:,7:]=0
        self.robot.write_root_pose_to_sim(root[:,:7]); self.robot.write_root_velocity_to_sim(root[:,7:]); self.robot.write_joint_state_to_sim(self.robot.data.default_joint_pos.clone(),self.robot.data.default_joint_vel.clone()); self.robot.reset(); self.camera.reset(); self.contact.reset()
        for _ in range(5): self._tick(0,0)
        self.prev=float(np.linalg.norm(self.goal-self.pose()[:2])); return self._obs(),{}
    def step(self, action):
        v,w=np.clip(action,-1,1)*[1.2,1.5]; force=self._tick(v,w); self.steps+=1
        pose=self.pose(); distance=float(np.linalg.norm(self.goal-pose[:2])); collision=force>100.; success=distance<.35
        reward=5*(self.prev-distance)-.01-5*collision+10*success; self.prev=distance
        return self._obs(),float(reward),bool(collision or success),bool(self.steps>=self.max_steps and not (collision or success)),{'pose':pose,'lidar':scan_static(pose,self.obstacles),'collision':collision,'success':success,'contact_force':force}
