"""Closed-loop evaluation on fixed seeded goals; no teacher action at inference."""
import argparse
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--episodes',type=int,default=10); p.add_argument('--seed',type=int,default=1000); p.add_argument('--max-steps',type=int,default=1200); p.add_argument('--output',default='runs/bc_eval.json'); p.add_argument('--rack-usd'); AppLauncher.add_app_launcher_args(p); args=p.parse_args(); args.enable_cameras=True
app=AppLauncher(args).app
try:
    import json,time
    from pathlib import Path
    import numpy as np
    import torch
    from warehouse_nav.models.policy import Policy
    from warehouse_nav.planning.astar import Grid
    from warehouse_nav.planning.dwa import Expert
    from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
    ck=torch.load(args.checkpoint,map_location=args.device,weights_only=True); model=Policy(**ck['config']).to(args.device); model.load_state_dict(ck['model']); model.eval()
    env=WarehouseNavEnv(args.device,not args.headless,args.rack_usd,max_steps=args.max_steps); grid=Grid(env.obstacles); rows=[]; rng=np.random.default_rng(args.seed)
    for ep in range(args.episodes):
        torch.manual_seed(args.seed+ep); obs,_=env.reset(seed=args.seed+ep); pose=env.pose(); start=pose.copy(); env.goal,path=grid.sample_goal(pose[:2],rng); env.prev=float(np.linalg.norm(env.goal-pose[:2])); tracker=Expert(path); length=0.; latency=[]; trajectory=[pose.tolist()]; outcome='timeout'; commands=[]
        for k in range(args.max_steps):
            if not app.is_running(): outcome='interrupted'; break
            waypoint=tracker.waypoint(pose); dx,dy=waypoint-pose[:2]; c,s=np.cos(pose[2]),np.sin(pose[2]); state=np.array([c*dx+s*dy,-s*dx+c*dy,*obs['state'][2:]],np.float32)
            t=time.perf_counter()
            with torch.inference_mode(): action=model.sample(*(torch.as_tensor(a,device=args.device).unsqueeze(0) for a in (obs['rgb'],obs['depth'],state)))[0,0].cpu().numpy()
            latency.append(time.perf_counter()-t); commands.append(action.tolist()); obs,_,done,trunc,info=env.step(action); new=info['pose']; length+=float(np.linalg.norm(new[:2]-pose[:2])); pose=new; trajectory.append(pose.tolist())
            if done: outcome='collision' if info['collision'] else 'success'; break
            if trunc: break
        row=dict(episode=ep,start=start.tolist(),goal=env.goal.tolist(),outcome=outcome,steps=len(commands),sim_seconds=.1*len(commands),path_length=length,planned_length=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),final_distance=float(np.linalg.norm(env.goal-pose[:2])),p95_inference_ms=float(np.percentile(latency,95)*1000) if latency else None,path=path.tolist(),trajectory=trajectory,commands=commands); rows.append(row); print({k:v for k,v in row.items() if k not in ('path','trajectory','commands')},flush=True)
        out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(dict(seed=args.seed,checkpoint=args.checkpoint,episodes=rows),indent=2))
        if outcome=='interrupted': break
finally: app.close()
