"""Short open-loop Isaac Lab locomotion check. No policy, training, or benchmark changes."""
import argparse
from scripts.traffic_shutdown import close_app
from isaaclab.app import AppLauncher

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene",choices=["static","traffic"],default="traffic")
    p.add_argument("--steps",type=int,default=30)
    p.add_argument("--linear",type=float,default=.3,help="Normalized fixed forward action")
    p.add_argument("--output",required=True)
    p.add_argument("--ground-only",action="store_true")
    AppLauncher.add_app_launcher_args(p);p.set_defaults(device="cuda:0");a=p.parse_args()
    if not 10<=a.steps<=40 or not .1<=a.linear<=.4:p.error("Use 10–40 steps and normalized linear action .1–.4")
    from pathlib import Path
    out=Path(a.output)
    if out.exists():p.error("Output exists; use a new path")
    out.parent.mkdir(parents=True,exist_ok=True)
    a.enable_cameras=True;app=AppLauncher(a).app
    success=False
    try:
        import json,math
        import numpy as np
        from warehouse_nav.simulation.dynamic_traffic import make_scenario
        from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
        from warehouse_nav.simulation.isaac.controller import wheel_targets
        if a.scene=="traffic":
            from warehouse_nav.simulation.isaac.traffic_env import TrafficEnv
            env=TrafficEnv(a.device,not a.headless,max_steps=a.steps+10)
        else:env=WarehouseNavEnv(a.device,not a.headless,max_steps=a.steps+10)
        s=make_scenario(41000,"crossing")
        opts={"start":[*s.start,s.yaw],"goal":s.goal}
        if a.scene=="traffic":opts["traffic"]=s.track
        env.reset(seed=s.seed,options=opts)
        robot=env.robot;view=robot.root_physx_view
        ids=env.ids
        def arr(x):
            if hasattr(x,"detach"):x=x.detach().cpu().numpy()
            return np.asarray(x)
        def optional(method,ids=None):
            try:
                x=arr(getattr(view,method)())
                x=x[0] if x.ndim>=2 else x
                if ids is not None:x=x[ids]
                return x.tolist()
            except Exception as exc:
                return {"unavailable":str(exc)}
        def at(step):
            return dict(step=step,pose=env.pose().tolist(),cached_root_xyz=arr(robot.data.root_pos_w)[0].tolist(),
                        physx_root_transform=optional("get_root_transforms"),
                        cached_root_velocity=arr(robot.data.root_lin_vel_w)[0].tolist(),
                        physx_root_velocity=optional("get_root_velocities"),
                        wheel_velocity=arr(robot.data.joint_vel)[0,ids].tolist(),
                        wheel_position=arr(robot.data.joint_pos)[0,ids].tolist(),
                        cached_wheel_target=arr(robot.data.joint_vel_target)[0,ids].tolist(),
                        physx_wheel_velocity=optional("get_dof_velocities",ids),
                        physx_wheel_target=optional("get_dof_velocity_targets",ids))
        expected=wheel_targets(a.linear*1.2,0).tolist()
        report=dict(scene=a.scene,device=a.device,action=[a.linear,0],expected_wheel_target=expected,
                    is_fixed_base=bool(robot.is_fixed_base),joint_names=list(robot.joint_names),wheel_ids=[int(i) for i in ids],
                    backend=dict(damping=optional("get_dof_dampings",ids),stiffness=optional("get_dof_stiffnesses",ids),
                                 max_forces=optional("get_dof_max_forces",ids),max_velocities=optional("get_dof_max_velocities",ids)),
                    ground=[],airborne=[])
        def save():
            tmp=out.with_suffix(out.suffix+".tmp")
            tmp.write_text(json.dumps(report,indent=2,allow_nan=False));tmp.replace(out)
        def run(rows,n,label):
            rows.append(at(0))
            for k in range(n):
                if not app.is_running():raise RuntimeError("Diagnostic interrupted")
                _,_,done,_,info=env.step(np.array([a.linear,0],np.float32))
                z=at(k+1);z["contact_force"]=float(info["contact_force"]);rows.append(z)
                if k==0 or (k+1)%5==0 or k==n-1:
                    print(f"[{label}] step={k+1} pose={z['pose']} root_xyz={z['cached_root_xyz']} wheel_target={z['physx_wheel_target']} wheel_speed={z['wheel_velocity']} contact={z['contact_force']:.2f}",flush=True)
                if done:
                    print(f"[{label}] terminated by environment",flush=True);break
        print(f"[drive] scene={a.scene} device={a.device} fixed_base={report['is_fixed_base']} wheel_ids={ids} requested_wheel_rad_s={expected}",flush=True)
        print("[drive] backend gains and limits:",json.dumps(report["backend"]),flush=True)
        run(report["ground"],a.steps,"ground")
        start=np.asarray(report["ground"][0]["pose"][:2])
        end=np.asarray(report["ground"][-1]["pose"][:2])
        cached_disp=float(np.linalg.norm(end-start))
        def raw_xy(row):
            x=row["physx_root_transform"]
            return np.asarray(x[:2]) if isinstance(x,list) else None
        before,after=raw_xy(report["ground"][0]),raw_xy(report["ground"][-1])
        direct_disp=float(np.linalg.norm(after-before)) if before is not None and after is not None else None
        report["ground_displacement_m"]=cached_disp;report["physx_ground_displacement_m"]=direct_disp
        report["ground_pass"]=cached_disp>.1 and (direct_disp is None or abs(direct_disp-cached_disp)<.05)
        print(f"[drive] Ground displacement: cached={cached_disp:.6f}m direct PhysX={direct_disp}m",flush=True)
        save()
        if not a.ground_only and not report["ground_pass"]:
            # Isolate wheels from ground contact, diagnostic only (not a benchmark).
            # Reset at the original safe start and raise the chassis. During the
            # next two control ticks it remains above the ground under gravity.
            env.reset(seed=s.seed,options=opts)
            root=robot.data.root_state_w.clone()
            root[:,2]=.8
            robot.write_root_pose_to_sim(root[:,:7])
            robot.write_root_velocity_to_sim(root[:,7:]*0)
            robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(),robot.data.default_joint_vel.clone())
            robot.reset()
            print("[drive] Airborne wheel probe (2 control steps, no policy)...",flush=True)
            run(report["airborne"],2,"airborne")
            report["airborne_min_root_z_m"]=min(x["cached_root_xyz"][2] for x in report["airborne"])
            save()
        print(f"[drive] {'PASS' if report['ground_pass'] else 'FAIL'} ground motion; report saved: {out}",flush=True)
        print("[drive] Closing Isaac Sim...",flush=True)
        success=report["ground_pass"]
        if not success:raise RuntimeError("Ground locomotion failed; see diagnostic report")
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        close_app(app,a.headless,success)
if __name__=="__main__":main()
