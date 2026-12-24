"""Audit live depth against known simulated carton. Truth is EVALUATION ONLY."""
import argparse,json,traceback
from pathlib import Path
import numpy as np
from scripts.evaluate_cf18_flow_candidates import sha256
from warehouse_nav.counterfactual.stress_plan import scenes,PROTOCOL
from warehouse_nav.counterfactual.camera_calibration import camera_from_robot,pose_disagreement,audit_depth
from scripts.traffic_shutdown import close_app

AUDIT_PROTOCOL='cf19d_camera_pose_audit_v1'

def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--output',required=True)
    AppLauncher.add_app_launcher_args(p);a=p.parse_args()
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    path=Path(a.plan);plan=json.loads(path.read_text())
    if plan['protocol']!=PROTOCOL:raise ValueError('Require Phase21A stress plan')
    spec=scenes(plan['cohort'])['clutter'];a.enable_cameras=True
    if json.loads(json.dumps(spec.metadata()))!=plan['scenes']['clutter']:raise ValueError('Scene metadata mismatch')
    app=AppLauncher(a).app;finished=False
    try:
        from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
        env=WarehouseNavEnv(a.device,not a.headless,max_steps=100,scene_spec=spec)
        rows=[]
        def record(obs,mission,mode,requested=None):
            camera=env.camera.data;K=camera.intrinsic_matrices[0].detach().cpu().numpy()
            cached_p=camera.pos_w[0].detach().cpu().numpy();cached_q=camera.quat_w_ros[0].detach().cpu().numpy()
            p,q=camera_from_robot(env.robot)
            row=dict(seed=mission['seed'],mode=mode,requested=requested,actual_pose=env.pose().tolist(),
                cached_pos=cached_p.tolist(),cached_quat=cached_q.tolist(),composed_pos=p.tolist(),composed_quat=q.tolist(),
                disagreement=pose_disagreement(p,q,cached_p,cached_q),
                cached=audit_depth(obs['depth'],K,cached_p,cached_q,mission['target_box']),
                composed=audit_depth(obs['depth'],K,p,q,mission['target_box']))
            rows.append(row)
            print(row,flush=True)
        for mission in plan['missions']:
            if not app.is_running():raise RuntimeError('App interrupted')
            box=np.asarray(mission['target_box'],float);start=np.asarray(mission['start'][:2])
            axis=(start-box[:2])/np.linalg.norm(start-box[:2]);yaw=float(np.arctan2(-axis[1],-axis[0]))
            # These are calibration views, not navigation-policy inputs.
            for distance in (2.1,1.8,1.4):
                xy=box[:2]+axis*distance;pose=[*xy.tolist(),yaw]
                if any(abs(xy[0]-cx)<=l/2+.46 and abs(xy[1]-cy)<=w/2+.46 for cx,cy,l,w in spec.actual()):
                    raise ValueError(f'Calibration pose occupied for seed {mission["seed"]}')
                obs,_=env.reset(seed=int(mission['seed']),options={'start':pose,'goal':mission['goal']})
                record(obs,mission,'stationary',pose)
                if distance==2.1:
                    # Also verify the camera extrinsics during actual motion.
                    for step in range(10):
                        obs,_,done,trunc,info=env.step(np.array([.2,0.],np.float32))
                        if done or trunc:raise RuntimeError('Unexpected terminal during camera audit')
                        if step in (4,9):record(obs,mission,'moving')
        n=len(rows);passed=sum(r['composed']['passed'] for r in rows)
        moving=[r for r in rows if r['mode']=='moving']
        per_seed={str(m['seed']):sum(r['composed']['passed'] for r in rows if r['seed']==m['seed']) for m in plan['missions']}
        gate=(passed/n>=.8 and all(x>=3 for x in per_seed.values()) and sum(r['composed']['passed'] for r in moving)/len(moving)>=.75)
        report=dict(protocol=AUDIT_PROTOCOL,complete=True,plan_sha256=sha256(path),cohort=plan['cohort'],
            mission_seeds=[m['seed'] for m in plan['missions']],frames=n,
            cached_passed=sum(r['cached']['passed'] for r in rows),composed_passed=passed,
            moving_frames=len(moving),moving_composed_passed=sum(r['composed']['passed'] for r in moving),
            per_seed_composed=per_seed,gate_pass=bool(gate),rows=rows)
        with out.open('x',encoding='utf8') as f:json.dump(report,f,indent=2,allow_nan=False)
        print({k:v for k,v in report.items() if k!='rows'},flush=True)
        if not gate:raise RuntimeError('Composed camera projection failed gate; do not proceed with recovery')
        finished=True
    except BaseException:
        traceback.print_exc();raise
    finally:close_app(app,a.headless,finished)
if __name__=='__main__':main()
