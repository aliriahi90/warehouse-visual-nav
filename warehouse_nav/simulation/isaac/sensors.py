import torch
import isaaclab.sim as sim_utils
from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg

def make_sensors(annotations=False):
    types=["rgb","distance_to_image_plane"]
    extra={}
    if annotations:
        types.append("semantic_segmentation")
        extra=dict(colorize_semantic_segmentation=False,semantic_filter=["class"])
    camera=Camera(CameraCfg(prim_path='/World/Robot/base_link/Camera',height=224,width=224,update_period=.1,
        data_types=types,**extra,spawn=sim_utils.PinholeCameraCfg(focal_length=24,horizontal_aperture=36,clipping_range=(.1,20.)),
        offset=CameraCfg.OffsetCfg(pos=(.34,0,.35),rot=(.5,-.5,.5,-.5),convention='ros')))
    contact=ContactSensor(ContactSensorCfg(prim_path='/World/Robot/base_link',update_period=0.))
    return camera,contact

def scan_static(pose, footprints, max_range=12.):
    """Analytic planar LiDAR proxy against static AABBs; not RTX or dynamic sensing."""
    import numpy as np
    x,y,yaw=pose; a=yaw+np.arange(360)*np.pi/180
    d=np.stack([np.cos(a),np.sin(a)],axis=1); d=np.where(abs(d)<1e-9,1e-9,d)
    out=np.full(360,max_range)
    for cx,cy,l,w in footprints:
        t1=(np.array([cx-l/2,cy-w/2])-[x,y])/d; t2=(np.array([cx+l/2,cy+w/2])-[x,y])/d
        near=np.minimum(t1,t2).max(1); far=np.maximum(t1,t2).min(1)
        out=np.minimum(out,np.where((far>=np.maximum(near,0)),np.maximum(near,0),max_range))
    return out.astype(np.float32)
