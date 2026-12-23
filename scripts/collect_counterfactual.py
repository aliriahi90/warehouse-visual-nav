"""Render matched camera triples in a single Isaac Lab launch. No physical robot execution."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from isaaclab.app import AppLauncher

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--output',required=True)
    p.add_argument('--settle-frames',type=int,default=3);p.add_argument('--debug-dir')
    AppLauncher.add_app_launcher_args(p);a=p.parse_args()
    if a.settle_frames<2:p.error('--settle-frames must be >=2')
    data=json.loads(Path(a.plan).read_text()); expected=data.pop('plan_sha256')
    if data['schema']!='cf-plan-v1' or hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=expected:
        raise ValueError('Plan hash/schema incorrect')
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    # No overwrite; interrupted data is explicitly incomplete and never used for training.
    if out.exists():raise FileExistsError(out)
    a.enable_cameras=True; app=AppLauncher(a).app;success=False
    try:
        import torch,h5py
        from PIL import Image
        from pxr import Gf,UsdGeom
        import omni.usd
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import Camera,CameraCfg
        from warehouse_nav.simulation.scene_spec import SceneSpec
        from warehouse_nav.simulation.isaac.warehouse_scene import build_warehouse
        from warehouse_nav.counterfactual.geometry import BOX_SIZE,BOX_HEIGHT,projected_box_pixels
        from scripts.traffic_shutdown import close_app
        scene=SceneSpec(layout=data['scene']['layout'],lighting=data['scene']['lighting'])
        # Disable Fabric state bypass because we edit a visual-only USD transform.
        sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1/60,device=a.device,use_fabric=False))
        build_warehouse(scene_spec=scene)
        marker=sim_utils.CuboidCfg(size=(BOX_SIZE,BOX_SIZE,BOX_HEIGHT),
             visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.62,.42,.22)))
        marker.func('/World/CounterfactualCarton',marker,translation=(0.,0.,100.))
        stage=omni.usd.get_context().get_stage()
        prim=stage.GetPrimAtPath('/World/CounterfactualCarton')
        ops=UsdGeom.Xformable(prim).GetOrderedXformOps()
        translate_op=next((op for op in ops if op.GetOpType()==UsdGeom.XformOp.TypeTranslate),None)
        if translate_op is None:raise RuntimeError('Carton translate op missing')
        vec_type=Gf.Vec3d if translate_op.GetPrecision()==UsdGeom.XformOp.PrecisionDouble else Gf.Vec3f
        camera=Camera(CameraCfg(prim_path='/World/CounterfactualCamera',update_period=0.,
            height=224,width=224,data_types=['rgb','distance_to_image_plane'],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.,horizontal_aperture=36.,clipping_range=(.1,20.))))
        sim.reset()
        def frame(box):
            xyz=(0.,0.,100.) if box is None else (float(box[0]),float(box[1]),BOX_HEIGHT/2)
            if not translate_op.Set(vec_type(*xyz)):raise RuntimeError('Failed to move visual carton')
            for _ in range(a.settle_frames):
                sim.step(render=True);camera.update(sim.get_physics_dt());_ = camera.data.output
            d=camera.data.output
            rgb=d['rgb'][0,:,:,:3].detach().cpu().numpy().astype(np.uint8).copy()
            depth=d['distance_to_image_plane'][0].detach().cpu().numpy().astype(np.float32).copy()
            depth=np.nan_to_num(depth,nan=20.,posinf=20.,neginf=20.).clip(0,20)
            if rgb.shape!=(224,224,3) or depth.shape!=(224,224,1) or not ((depth>.1)&(depth<19.9)).any():
                raise RuntimeError('Invalid camera output')
            return rgb,depth
        with h5py.File(out,'x') as f:
            f.attrs.update(schema='cf-render-v1',role=data['role'],plan_sha256=expected,complete=False,
                 requested=len(data['fixtures']),accepted=0,rejected=0,scene=json.dumps(data['scene']),supervision='analytic_disc_clearance')
            for i,row in enumerate(data['fixtures']):
                if not app.is_running():raise RuntimeError('Interrupted')
                x,y,yaw=row['pose']; c,s=np.cos(yaw),np.sin(yaw)
                eye=[x+.34*c,y+.34*s,.45];target=[eye[0]+c,eye[1]+s,eye[2]]
                camera.set_world_poses_from_view(torch.tensor([eye],device=sim.device,dtype=torch.float32),
                    torch.tensor([target],device=sim.device,dtype=torch.float32))
                frames=[frame(box) for box in row['boxes']]
                rgb=np.stack([x[0] for x in frames]);dep=np.stack([x[1] for x in frames])
                # In each changed view the foreground must introduce closer depth.
                K=camera.data.intrinsic_matrices[0].detach().cpu().numpy()
                checks=[projected_box_pixels(row['pose'],row['boxes'][j],K,dep[0],dep[j]) for j in (1,2)]
                visible=np.array([v[0] for v in checks]); expected_pixels=np.array([v[1] for v in checks])
                verified=bool(np.all(visible>=30) and np.all(visible>=.35*np.maximum(expected_pixels,1)))
                if a.debug_dir and (i<4 or (not verified and f.attrs['rejected']<4)):
                    folder=Path(a.debug_dir);folder.mkdir(parents=True,exist_ok=True)
                    Image.fromarray(np.concatenate(rgb,axis=1)).save(folder/f"pair_{row['seed']}.png")
                    Image.fromarray(np.concatenate((dep[...,0]/20*255).astype(np.uint8),axis=1)).save(folder/f"depth_{row['seed']}.png")
                if not verified:
                    g=f.create_group(f"rejected_{row['seed']:06d}")
                    g.attrs['seed']=row['seed'];g.attrs['visible_pixels']=visible;g.attrs['expected_pixels']=expected_pixels
                    f.attrs['rejected']+=1;f.flush()
                    print(f"REJECT {row['seed']}: correct depth={visible.tolist()}, expected={expected_pixels.tolist()}",flush=True)
                    continue
                g=f.create_group(f"pair_{row['seed']:06d}")
                g.attrs['seed']=row['seed'];g.attrs['boxes']=json.dumps(row['boxes']);g.attrs['visible_pixels']=visible;g.attrs['expected_pixels']=expected_pixels
                g.create_dataset('rgb',data=rgb,compression='lzf')
                g.create_dataset('depth',data=dep.astype(np.float16),compression='lzf')
                for k in ['pose','velocity','goal','state','actions','clearance','progress','risk','certain','best']:
                    g.create_dataset(k,data=np.asarray(row[k],dtype=np.int64 if k=='best' else np.uint8 if k in ('risk','certain') else np.float32))
                f.attrs['accepted']+=1;f.flush()
                print(f"Pair {i+1}/{len(data['fixtures'])} seed={row['seed']} visible={visible.tolist()} best={row['best']}",flush=True)
            f.attrs['complete']=True;f.flush()
            if f.attrs['accepted'] < .8*f.attrs['requested']:
                raise RuntimeError('Fewer than 80% fixtures verified. Inspect debug images and projection before training.')
        success=True;print(f"Saved {out}",flush=True)
    finally:
        from scripts.traffic_shutdown import close_app
        close_app(app,a.headless,success)
if __name__=='__main__':main()
