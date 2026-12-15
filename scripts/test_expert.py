"""Run autonomous episodes on the Phase 1 Isaac environment."""
import argparse
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(); p.add_argument('--episodes',type=int,default=5); p.add_argument('--seed',type=int,default=42); p.add_argument('--max-steps',type=int,default=1200); p.add_argument('--output',default='runs/expert_phase2.json'); p.add_argument('--rack-usd'); AppLauncher.add_app_launcher_args(p); args=p.parse_args(); args.enable_cameras=True
app=AppLauncher(args).app
try:
    import json,time
    from pathlib import Path
    import numpy as np
    from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
    from warehouse_nav.simulation.isaac.sensors import scan_static
    from warehouse_nav.planning.astar import Grid
    from warehouse_nav.planning.dwa import Expert
    env=WarehouseNavEnv(args.device,not args.headless,args.rack_usd,max_steps=args.max_steps); grid=Grid(env.obstacles); rng=np.random.default_rng(args.seed); rows=[]
    for ep in range(args.episodes):
        obs,_=env.reset(seed=args.seed+ep); pose=env.pose(); start=pose.copy(); env.goal,path=grid.sample_goal(pose[:2],rng); env.prev=float(np.linalg.norm(env.goal-pose[:2])); obs=env._obs(); expert=Expert(path); scan=scan_static(pose,env.obstacles); length=0.; blocked=0; stagnant=0; t0=time.perf_counter(); trajectory=[pose.tolist()]; info={}; outcome='timeout'
        for k in range(args.max_steps):
            if not app.is_running(): outcome='interrupted'; break
            action,diag=expert.action(pose,obs['state'][2:],scan); blocked+=int(diag['blocked']); obs,_,done,trunc,info=env.step(action); new=info['pose']; length+=float(np.linalg.norm(new[:2]-pose[:2])); stagnant+=int(np.linalg.norm(new[:2]-pose[:2])<.002); pose=new; scan=info['lidar']; trajectory.append(pose.tolist())
            if done: outcome='collision' if info['collision'] else 'success'; break
            # Respect the environment episode boundary.
            if trunc: break
        row=dict(episode=ep,start=start.tolist(),goal=env.goal.tolist(),outcome=outcome,steps=len(trajectory)-1,sim_seconds=(len(trajectory)-1)*.1,wall_seconds=time.perf_counter()-t0,path_length=length,planned_length=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),blocked_steps=blocked,low_translation_steps=stagnant,final_distance=float(np.linalg.norm(env.goal-pose[:2])),path=path.tolist(),trajectory=trajectory); rows.append(row); print({k:v for k,v in row.items() if k not in ('path','trajectory')},flush=True)
        out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps({'seed':args.seed,'scan':'static_analytic','episodes':rows},indent=2))
        if outcome=='interrupted': break
    print('Success rate:',sum(r['outcome']=='success' for r in rows)/max(1,len(rows)))
finally: app.close()
