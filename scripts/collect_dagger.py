"""Collect a new, separately versioned DAgger round. Requires a BC checkpoint."""
import argparse
from isaaclab.app import AppLauncher

def main():
    p=argparse.ArgumentParser();p.add_argument("--config",default="configs/collection_v3.yaml")
    p.add_argument("--checkpoint",required=True);p.add_argument("--output",required=True)
    p.add_argument("--round",type=int,default=1);p.add_argument("--seed",type=int,default=2000)
    p.add_argument("--episodes",type=int,default=10);p.add_argument("--max-steps",type=int,default=600)
    p.add_argument("--beta",type=float,default=.2);p.add_argument("--no-shield",action="store_true");p.add_argument("--rack-usd")
    AppLauncher.add_app_launcher_args(p);a=p.parse_args()
    if min(a.episodes,a.max_steps,a.round)<1 or not 0<=a.beta<=1:p.error("Invalid round, episode count, max steps or beta")
    a.enable_cameras=True;app=AppLauncher(a).app
    try:
        import hashlib,json
        from pathlib import Path
        import h5py,numpy as np,torch
        from warehouse_nav.models.policy import Policy
        from warehouse_nav.data.v3_config import read_config,fingerprint
        from warehouse_nav.data.scenario_sampler import schedule,ScenarioSampler
        from warehouse_nav.data.dagger import dagger_rollout,dagger_priority
        from warehouse_nav.data.v3_writer import BufferedWriter
        from warehouse_nav.planning.astar import Grid
        from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
        from warehouse_nav.simulation.isaac.sensors import scan_static
        cfg=read_config(a.config);cfg.update(seed=a.seed,episodes=a.episodes,max_steps=a.max_steps)
        ck_path=Path(a.checkpoint)
        with ck_path.open("rb") as f:ck_sha=hashlib.file_digest(f,"sha256").hexdigest()
        ck=torch.load(ck_path,map_location=a.device,weights_only=True)
        if ck["config"]["horizon"]!=1:raise ValueError("Initial DAgger implementation requires horizon=1 checkpoint")
        model=Policy(**ck["config"]).to(a.device);model.load_state_dict(ck["model"]);model.eval()
        base_hash,_=fingerprint(cfg,a.rack_usd)
        metadata=dict(version="dagger-v1",collection_hash=base_hash,checkpoint_sha256=ck_sha,round=a.round,beta=a.beta,shield=not a.no_shield)
        keyhash=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest()
        env=WarehouseNavEnv(a.device,not a.headless,a.rack_usd,max_steps=a.max_steps)
        init=cfg["initialization"];grid=Grid(env.obstacles,inflation=init["obstacle_clearance"])
        names=schedule(cfg["scenario_sampling"],a.episodes,a.seed)
        def student(rgb,depth,state):
            with torch.inference_mode():
                return model.sample(*(torch.as_tensor(x,device=a.device).unsqueeze(0) for x in (rgb,depth,state)))[0,0].cpu().numpy()
        out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
        with h5py.File(out,"a") as f:
            if (len(f) or "collection_hash" in f.attrs) and f.attrs.get("collection_hash")!=keyhash:
                raise ValueError("Existing file has different DAgger settings; choose a new output")
            f.attrs.update(schema="warehouse-dagger-v1",collection_hash=keyhash,collection_config=json.dumps(metadata),
                           domain="simulation",teacher_version="align-v2",scan="static_analytic",dt=.1,action_scale=[1.2,1.5])
            for i,name in enumerate(names):
                if not app.is_running():break
                seed=a.seed+i;key=f"episode_{seed:09d}";pending="pending_"+key
                if key in f:continue
                if pending in f:del f[pending]
                torch.manual_seed(seed)
                scenario=ScenarioSampler(grid,seed,init["minimum_goal_distance"],init["random_start"],init["random_heading"]).sample(name)
                g=f.create_group(pending);g.attrs.update(seed=seed,scenario_type=name,layout="warehouse_default",
                    goal=scenario.goal,requested_start=[*scenario.start,scenario.yaw],planned_length=scenario.path_length,
                    turn_complexity=scenario.turn_complexity,collection_method="dagger",dagger_round=a.round,beta=a.beta)
                g.create_dataset("path",data=scenario.path)
                writer=BufferedWriter(g)
                result=dagger_rollout(env,scenario,seed,cfg,scan_static,student,writer.append,a.beta,not a.no_shield,app.is_running);writer.flush()
                if result["outcome"]=="interrupted":f.flush();break
                for k,v in result.items():
                    if k.startswith("final_"):g.create_dataset(k,data=v)
                    else:g.attrs[k]=v
                g.create_dataset("sampling_priority",data=dagger_priority(g).astype(np.float32))
                f.flush();f.move(pending,key);f.flush()
                print(key,name,{k:v for k,v in result.items() if not k.startswith("final_") and k!="start"},flush=True)
    finally:app.close()
if __name__=="__main__":main()
