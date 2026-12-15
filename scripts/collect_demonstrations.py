import argparse
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(); p.add_argument('--episodes',type=int,default=10); p.add_argument('--seed',type=int,default=200); p.add_argument('--max-steps',type=int,default=1200); p.add_argument('--output',default='data/expert_pilot.h5'); p.add_argument('--rack-usd'); AppLauncher.add_app_launcher_args(p); args=p.parse_args(); args.enable_cameras=True
app=AppLauncher(args).app
try:
    import h5py, numpy as np
    from pathlib import Path
    from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
    from warehouse_nav.simulation.isaac.sensors import scan_static
    from warehouse_nav.planning.astar import Grid
    from warehouse_nav.planning.dwa import Expert
    env=WarehouseNavEnv(args.device,not args.headless,args.rack_usd,max_steps=args.max_steps); grid=Grid(env.obstacles)
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    with h5py.File(args.output,'a') as f:
        if len(f) and f.attrs.get('teacher_version')!='align-v2': raise ValueError('Use a new output file for the updated teacher')
        if len(f) and f.attrs.get('max_steps')!=args.max_steps: raise ValueError('Episode budget changed; use a new file')
        f.attrs['teacher_version']='align-v2'; f.attrs['max_steps']=args.max_steps; f.attrs['schema']='warehouse-v1'; f.attrs['action_scale']=[1.2,1.5]; f.attrs['dt']=.1; f.attrs['domain']='simulation'; f.attrs['scan']='static_analytic'
        for ep in range(args.episodes):
            seed=args.seed+ep; key=f'episode_{seed:09d}'; tmp='pending_'+key
            if key in f: continue
            if tmp in f: del f[tmp]
            obs,_=env.reset(seed=seed); pose=env.pose(); env.goal,path=grid.sample_goal(pose[:2],np.random.default_rng(seed)); env.prev=float(np.linalg.norm(env.goal-pose[:2])); obs=env._obs(); expert=Expert(path); scan=scan_static(pose,env.obstacles)
            g=f.create_group(tmp); g.attrs['goal']=env.goal; g.attrs['start']=pose; g.attrs['seed']=seed; g.attrs['layout']='warehouse_default'; g.create_dataset('path',data=path)
            outcome='timeout'
            for t in range(args.max_steps):
                if not app.is_running(): outcome='interrupted'; break
                action,diag=expert.action(pose,obs['state'][2:],scan); waypoint=np.asarray(diag['waypoint']); dx,dy=waypoint-pose[:2]; c,s=np.cos(pose[2]),np.sin(pose[2]); state=np.array([c*dx+s*dy,-s*dx+c*dy,*obs['state'][2:]],np.float32)
                nxt,reward,done,trunc,info=env.step(action)
                # Environment and collector share the same horizon.
                row=dict(rgb=obs['rgb'],depth=obs['depth'].astype(np.float16),state=state,action=np.asarray(action,np.float32),pose=pose.astype(np.float32),lidar=scan.astype(np.float32),waypoint=waypoint.astype(np.float32),time=np.float64(t*.1),reward=np.float32(reward),terminated=np.bool_(done),truncated=np.bool_(trunc),blocked=np.bool_(diag['blocked']))
                for name,val in row.items():
                    val=np.asarray(val)
                    if name not in g: g.create_dataset(name,shape=(0,*val.shape),maxshape=(None,*val.shape),dtype=val.dtype,chunks=(1,*val.shape),compression='lzf')
                    ds=g[name]; ds.resize(t+1,axis=0); ds[t]=val
                obs=nxt; pose=info['pose']; scan=info['lidar']
                if done: outcome='collision' if info['collision'] else 'success'; break
            g.attrs['outcome']=outcome; g.create_dataset('final_rgb',data=obs['rgb']); g.create_dataset('final_depth',data=obs['depth'].astype(np.float16)); g.create_dataset('final_pose',data=pose); f.flush()
            if outcome=='interrupted': break
            f.move(tmp,key); f.flush(); print(key,outcome,t+1,flush=True)
finally: app.close()
