"""Reactive shared breakaway gate; counts all physical ticks, including recovery."""
import argparse,traceback
from pathlib import Path
import numpy as np
from scripts.audit_cf21a_motion import ACTIONS,STEPS,REPEATS
from scripts.traffic_shutdown import close_app
from warehouse_nav.counterfactual.stress_plan import validate_plan
from warehouse_nav.counterfactual.breakaway import Breakaway,PARAMETERS
from warehouse_nav.planning.astar import Grid
from warehouse_nav.rl.ppo13_common import atomic_json,read_json,sha256

PROTOCOL='cf21a_breakaway_motion_audit_v2'
MAX_TICKS=STEPS+2*PARAMETERS['prime_steps']

def motion_metrics(records,action,terminated,completed,blocked,pending):
    p=np.asarray([r['pose'] for r in records],float)
    delta=np.diff(p,axis=0);delta[:,2]=np.arctan2(np.sin(delta[:,2]),np.cos(delta[:,2]))
    nominal=np.asarray([not r['breakaway_active'] for r in records[1:]],bool)
    d=delta[nominal];dist=float(np.linalg.norm(d[:,:2].sum(axis=0)));yaw=float(d[:,2].sum())
    peak=max([float(r['contact_force']) for r in records[1:]],default=0.)
    moving=dist>=.1 if action[1]==0 else np.sign(action[1])*yaw>=.20
    if action[0]>0 and action[1]!=0:moving=bool(moving and .05<=dist<=.45)
    if action[0]==0:moving=bool(moving and dist<=.12)
    return dict(requested_ticks=int(nominal.sum()),physical_ticks=len(delta),breakaway_ticks=int((~nominal).sum()),
                requested_displacement_m=dist,requested_yaw_change_rad=yaw,
                total_displacement_m=float(np.linalg.norm(p[-1,:2]-p[0,:2])),
                total_path_length_m=float(np.linalg.norm(delta[:,:2],axis=1).sum()),
                total_yaw_change_rad=float(delta[:,2].sum()),peak_contact_force_n=peak,
                passed=bool(moving and peak<=100. and nominal.sum()==STEPS and len(delta)<=MAX_TICKS
                            and not terminated and not blocked and not pending
                            and (~nominal).sum()==completed*PARAMETERS['prime_steps']))

def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',required=True);p.add_argument('--output',required=True)
    AppLauncher.add_app_launcher_args(p);a=p.parse_args()
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    plan=read_json(a.plan);spec=validate_plan(plan)['clean']
    grid=Grid(spec.planning(),inflation=.6)
    a.enable_cameras=True;app=AppLauncher(a).app;finished=False
    try:
        from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
        env=WarehouseNavEnv(a.device,not a.headless,max_steps=MAX_TICKS+1,scene_spec=spec)
        rows=[]
        report=dict(protocol=PROTOCOL,complete=False,plan_sha256=sha256(a.plan),cohort=plan['cohort'],
                    scene=spec.metadata(),steps=STEPS,repeats=REPEATS,actions=ACTIONS,
                    breakaway_parameters=PARAMETERS,gate_pass=False,rows=rows)
        def snapshot():
            robot=env.robot
            return dict(pose=env.pose().tolist(),wheel_velocity=robot.data.joint_vel[0,env.ids].detach().cpu().numpy().tolist(),
                        wheel_target=robot.data.joint_vel_target[0,env.ids].detach().cpu().numpy().tolist(),
                        root_lin_vel_b=robot.data.root_lin_vel_b[0].detach().cpu().numpy().tolist(),
                        root_ang_vel_b=robot.data.root_ang_vel_b[0].detach().cpu().numpy().tolist())
        for m in (plan['missions'][0],plan['missions'][-1]):
            for repeat in range(REPEATS):
                for name in list(ACTIONS) if repeat==0 else reversed(ACTIONS):
                    if not app.is_running():raise RuntimeError('Interrupted')
                    action=ACTIONS[name];obs,_=env.reset(seed=m['seed'],options={'start':m['start'],'goal':m['goal']})
                    recover=Breakaway();records=[snapshot()];requested=0;terminated=False
                    while (requested<STEPS or recover.pending) and len(records)-1<MAX_TICKS:
                        if not app.is_running():raise RuntimeError('Interrupted')
                        before=np.asarray(records[-1]['pose']);prime=recover.pending
                        if prime:
                            cmd,reason,_=recover.command(grid,before,obs['state'][2:],True)
                        else:
                            cmd=np.asarray(action,np.float32);reason='requested';requested+=1
                        obs,_,done,trunc,info=env.step(cmd);z=snapshot()
                        trigger=False if prime else recover.observe(cmd,before,z['pose'],True)
                        z.update(command=cmd.tolist(),contact_force=float(info['contact_force']),breakaway_active=prime,
                                 breakaway_trigger=trigger,reason=reason)
                        records.append(z)
                        if done or trunc:terminated=True;break
                    metrics=motion_metrics(records,action,terminated,recover.completed,recover.blocked,recover.pending)
                    row=dict(seed=m['seed'],repeat=repeat,command=name,action=action,terminated=terminated,
                             triggers=recover.triggers,completed=recover.completed,blocked=recover.blocked,**metrics,records=records)
                    rows.append(row);atomic_json(out,report)
                    print({k:v for k,v in row.items() if k!='records'},flush=True)
        counts={k:dict(passed=sum(r['passed'] for r in rows if r['command']==k),trials=sum(r['command']==k for r in rows)) for k in ACTIONS}
        gate=all(v['passed']==v['trials']==4 for v in counts.values())
        report.update(complete=True,counts=counts,gate_pass=bool(gate));atomic_json(out,report)
        print('Reactive motion gate:',counts,'gate_pass:',gate,flush=True)
        if not gate:raise RuntimeError('Reactive recovery gate failed. Keep report; do not evaluate.')
        finished=True
    except BaseException:
        traceback.print_exc();raise
    finally:close_app(app,a.headless,finished)
if __name__=='__main__':main()
