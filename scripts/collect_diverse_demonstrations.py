"""V3 entrypoint. V2 collector is intentionally untouched."""
import argparse
from isaaclab.app import AppLauncher
from warehouse_nav.simulation.scene_spec import SceneSpec,add_scene_args,scene_from_args,sample_scene_scenario

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/collection_v3.yaml")
    p.add_argument("--episodes",type=int);p.add_argument("--seed",type=int);p.add_argument("--max-steps",type=int)
    p.add_argument("--output");p.add_argument("--rack-usd")
    add_scene_args(p);AppLauncher.add_app_launcher_args(p);args=p.parse_args()
    scene=scene_from_args(args)
    from warehouse_nav.data.v3_config import read_config,fingerprint
    cfg=read_config(args.config)
    for name in ("episodes","seed","max_steps"):
        if getattr(args,name) is not None:cfg[name]=getattr(args,name)
    if min(cfg["episodes"],cfg["max_steps"])<1:p.error("positive episodes and max steps required")
    output=args.output or cfg["dataset"]["output"]
    args.enable_cameras=True;app=AppLauncher(args).app
    try:
        import hashlib,json
        import h5py
        import numpy as np
        from pathlib import Path
        from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
        from warehouse_nav.simulation.isaac.sensors import scan_static
        from warehouse_nav.planning.astar import Grid
        from warehouse_nav.data.scenario_sampler import ScenarioSampler,schedule
        from warehouse_nav.data.collection_v3 import rollout,frame_priority,invalidate_stalled_windows
        from warehouse_nav.data.v3_writer import BufferedWriter
        keyhash,metadata=fingerprint(cfg,args.rack_usd)
        if scene!=SceneSpec() or args.challenge_only:
            metadata=json.dumps(dict(base=json.loads(metadata),scene=scene.metadata(),challenge_only=args.challenge_only),sort_keys=True)
            keyhash=hashlib.sha256(metadata.encode()).hexdigest()
        names=schedule(cfg["scenario_sampling"],cfg["episodes"],cfg["seed"])
        env=WarehouseNavEnv(args.device,not args.headless,args.rack_usd,max_steps=cfg["max_steps"],scene_spec=scene)
        init=cfg["initialization"]
        Path(output).parent.mkdir(parents=True,exist_ok=True)
        with h5py.File(output,"a") as f:
            if (len(f) or "collection_hash" in f.attrs) and f.attrs.get("collection_hash")!=keyhash:raise ValueError("Different V3 settings or older dataset: use a new file")
            f.attrs.update(schema="warehouse-v3",teacher_version="align-v2+recovery-v3",collection_hash=keyhash,
                           collection_config=metadata,domain="simulation",scan="static_analytic",dt=.1,action_scale=[1.2,1.5])
            for i,name in enumerate(names):
                if not app.is_running():break
                seed=cfg["seed"]+i;key=f"episode_{seed:09d}";tmp="pending_"+key
                if key in f:continue
                if tmp in f:del f[tmp]
                scenario=sample_scene_scenario(scene,seed,name,init,args.challenge_only)
                g=f.create_group(tmp);g.attrs.update(seed=seed,scenario_type=name,layout="warehouse_"+scene.layout,lighting=scene.lighting,clutter=scene.clutter,clutter_pattern=scene.clutter_pattern,goal=scenario.goal,
                    requested_start=[*scenario.start,scenario.yaw],planned_length=scenario.path_length,
                    turn_complexity=scenario.turn_complexity,collection_method="diverse_expert")
                g.create_dataset("path",data=scenario.path)
                writer=BufferedWriter(g)
                result=rollout(env,scenario,seed,cfg,scan_static,writer.append,app.is_running);writer.flush()
                if result["outcome"]=="interrupted":
                    f.flush();break
                for k,v in result.items():
                    if k.startswith("final_"):g.create_dataset(k,data=v)
                    else:g.attrs[k]=v
                invalidate_stalled_windows(g,max(2,int(cfg["stagnation"]["window_seconds"]*cfg["control_hz"])))
                # Compute scores here; trainer uses exact eligible window indices.
                g.create_dataset("sampling_priority",data=frame_priority(g).astype(np.float32))
                f.flush();f.move(tmp,key);f.flush()
                print(key,name,result["outcome"],result["steps"],"recoveries",result["recovery_attempts"],flush=True)
    finally:app.close()

if __name__=="__main__":main()
