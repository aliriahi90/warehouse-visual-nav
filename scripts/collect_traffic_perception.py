"""Generate semantic-mask supervision, including hard negative warehouse frames."""
import argparse
from isaaclab.app import AppLauncher
from scripts.traffic_shutdown import close_app

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",required=True);p.add_argument("--role",choices=["train","val","test"],required=True)
    p.add_argument("--seed",type=int,required=True);p.add_argument("--episodes",type=int,default=6)
    p.add_argument("--views",type=int,default=24);p.add_argument("--stride",type=int,default=3)
    p.add_argument("--max-steps",type=int,default=600)
    p.add_argument("--color",choices=["red","blue","green","yellow","purple","gray","white","teal"],default="red")
    p.add_argument("--lighting",choices=["normal","dim","bright"],default="normal")
    AppLauncher.add_app_launcher_args(p);p.set_defaults(device="cuda:0");a=p.parse_args()
    if a.seed<0 or min(a.episodes,a.views)<0 or a.episodes+a.views<1 or min(a.stride,a.max_steps)<1:p.error("Invalid collection counts")
    from pathlib import Path
    root=Path(a.output);root.mkdir(parents=True,exist_ok=False)
    a.enable_cameras=True;app=AppLauncher(a).app;success=False
    try:
        import json
        import numpy as np
        from PIL import Image
        from warehouse_nav.perception.annotations import COLORS,semantic_mask,target_view
        from warehouse_nav.perception.perception_data import FORMAT,write_sequence
        from warehouse_nav.simulation.scene_spec import SceneSpec
        from warehouse_nav.simulation.dynamic_traffic import make_suite
        from warehouse_nav.simulation.isaac.traffic_env import TrafficEnv
        from warehouse_nav.planning.dwa import Expert
        from warehouse_nav.planning.yielding_guard import choose_yielding
        from warehouse_nav.data.collection_v3 import relative_state
        scene=SceneSpec(lighting=a.lighting)
        env=TrafficEnv(a.device,not a.headless,max_steps=a.max_steps,scene_spec=scene,annotations=True,actor_color=COLORS[a.color])
        sequences=[];debug_tags=set()
        def frame(obs,info,step):
            camera=env.camera.data
            ids=camera.output["semantic_segmentation"][0].detach().cpu().numpy()
            meta=camera.info
            meta=meta[0] if isinstance(meta,(list,tuple)) else meta
            segmeta=meta["semantic_segmentation"]
            if isinstance(segmeta,(list,tuple)):segmeta=segmeta[0]
            mask,targets=semantic_mask(ids,segmeta)
            if mask.shape!=obs["rgb"].shape[:2]:raise RuntimeError("Semantic/RGB shape mismatch")
            if mask.sum()>=12 and not np.any(obs["depth"][...,0][mask.astype(bool)]<19.9):
                raise RuntimeError("Actor mask has no valid depth; verify annotation synchronization")
            tag="positive" if mask.sum()>=12 else "negative"
            if tag not in debug_tags:
                overlay=obs["rgb"].copy();overlay[mask.astype(bool)]=[255,0,255]
                Image.fromarray(np.concatenate([obs["rgb"],overlay],axis=1)).save(root/f"debug_{tag}.png")
                print("[annotation]",tag,"IDs",targets,"pixels",int(mask.sum()),flush=True)
                debug_tags.add(tag)
            return dict(rgb=obs["rgb"].copy(),depth=obs["depth"].astype(np.float16),mask=mask,
                K=camera.intrinsic_matrices[0].cpu().numpy().astype(np.float32),
                camera_pos=camera.pos_w[0].cpu().numpy().astype(np.float32),
                camera_quat=camera.quat_w_ros[0].cpu().numpy().astype(np.float32),
                actor_xy=np.asarray(info["actor_xy"],np.float32),actor_velocity=np.asarray(info["actor_velocity"],np.float32),
                step=np.int32(step))
        if a.episodes:
            for s in make_suite(a.seed,a.episodes):
                obs,info=env.reset(seed=s.seed,options={"start":[*s.start,s.yaw],"goal":s.goal,"traffic":s.track})
                path=Expert(s.path());frames=[];outcome="timeout"
                for k in range(a.max_steps):
                    if not app.is_running():raise RuntimeError("Collection interrupted")
                    if k%a.stride==0:frames.append(frame(obs,info,k))
                    pose=env.pose();vel=obs["state"][2:];state=relative_state(pose,path.waypoint(pose),vel)
                    candidate,_=path.action(pose,vel,info["static_lidar"])
                    action,_=choose_yielding(candidate,state[:2],pose,vel,info["static_lidar"],info["actor_xy"],info["actor_velocity"])
                    obs,_,done,trunc,info=env.step(action)
                    if done:outcome="collision" if info["collision"] else "success";break
                    if trunc:break
                item=write_sequence(root,f"rollout_{s.seed}",frames,dict(seed=s.seed,kind="rollout",scenario=s.name,stride=a.stride,outcome=outcome))
                sequences.append(item);print(item,flush=True)
        for i in range(a.views):
            seed=a.seed+a.episodes+i
            if not app.is_running():raise RuntimeError("Collection interrupted")
            start,yaw,track=target_view(seed,scene)
            obs,info=env.reset(seed=seed,options={"start":[*start,yaw],"goal":start,"traffic":track})
            sequences.append(write_sequence(root,f"view_{seed}",[frame(obs,info,0)],dict(seed=seed,kind="view",scenario="targeted_view",stride=1)))
            if (i+1)%10==0:print(f"Targeted views {i+1}/{a.views}",flush=True)
        n=sum(s["frames"] for s in sequences);pos=sum(s["positive_frames"] for s in sequences)
        manifest=dict(format=FORMAT,complete=bool(0<pos<n),role=a.role,seed=a.seed,color=a.color,lighting=a.lighting,
                    frames=n,positive_frames=pos,negative_frames=n-pos,sequences=sequences,shape=[224,224],
                    limitation="Single box-size actor; perfect simulated ego pose; semantic masks only for supervision and evaluation.")
        tmp=root/"manifest.tmp";tmp.write_text(json.dumps(manifest,indent=2));tmp.replace(root/"manifest.json")
        print({k:v for k,v in manifest.items() if k!="sequences"},flush=True)
        if not manifest["complete"]:raise RuntimeError("Need both positive and negative labels; inspect debug frames / semantic mappings")
        success=True
    except BaseException:
        import traceback;traceback.print_exc();raise
    finally:close_app(app,a.headless,success)
if __name__=="__main__":main()
