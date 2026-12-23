"""Moving-base rigid camera extrinsics, and evaluation-only ray/box checks.

The controller uses current ego link pose and a measured fixed sensor mount,
not scene obstacle truth. Ray/box checks belong to the audit only.
"""
import numpy as np
from warehouse_nav.perception.rgbd_tracker import rotation_wxyz

# Exact mount in simulation/isaac/sensors.py (ROS optical convention).
MOUNT_XYZ=np.array([.34,0.,.35])
MOUNT_Q=np.array([.5,-.5,.5,-.5])

def quaternion_product(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if a.shape!=(4,) or b.shape!=(4,) or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Invalid quaternion')
    na=np.linalg.norm(a);nb=np.linalg.norm(b)
    if min(na,nb)<1e-10:raise ValueError('Zero quaternion')
    a=a/na;b=b/nb
    w=a[0]*b[0]-np.dot(a[1:],b[1:])
    xyz=a[0]*b[1:]+b[0]*a[1:]+np.cross(a[1:],b[1:])
    q=np.r_[w,xyz]
    return q/np.linalg.norm(q)

def compose_camera(link_pos,link_quat):
    link_pos=np.asarray(link_pos,float)
    if link_pos.shape!=(3,) or not np.isfinite(link_pos).all():raise ValueError('Invalid link position')
    pos=link_pos+rotation_wxyz(link_quat)@MOUNT_XYZ
    quat=quaternion_product(link_quat,MOUNT_Q)
    return pos,quat

def camera_from_robot(robot):
    """Use root LINK frame, not root center of mass. Isaac Lab 2.3.x."""
    data=robot.data
    p=data.root_link_pos_w[0].detach().cpu().numpy()
    q=data.root_link_quat_w[0].detach().cpu().numpy()
    return compose_camera(p,q)

def pose_disagreement(pos,q,other_pos,other_q):
    a=np.asarray(q,float);b=np.asarray(other_q,float)
    ang=2*np.arccos(np.clip(abs(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))),0.,1.))
    return dict(position_error_m=float(np.linalg.norm(np.asarray(pos)-other_pos)),orientation_error_deg=float(np.degrees(ang)))

def visible_box_depth(K,pos,q,box,shape,height=.78):
    """Audit only: optical-axis ray/AABB intersection for known simulated carton."""
    K=np.asarray(K,float);h,w=shape;v,u=np.indices((h,w))
    rays=np.stack([(u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],np.ones_like(u)],axis=-1)
    dirs=rays@rotation_wxyz(q).T
    dirs=np.where(np.abs(dirs)<1e-10,1e-10,dirs)
    cx,cy,l,ww=box;lo=np.array([cx-l/2,cy-ww/2,0.]);hi=np.array([cx+l/2,cy+ww/2,height])
    t1=(lo-np.asarray(pos))/dirs;t2=(hi-np.asarray(pos))/dirs
    near=np.minimum(t1,t2).max(-1);far=np.maximum(t1,t2).min(-1)
    valid=(far>=near)&(near>.1)&(near<20.)
    return near,valid

def audit_depth(depth,K,pos,q,box,tolerance=.14):
    depth=np.asarray(depth,float).squeeze()
    estimate,mask=visible_box_depth(K,pos,q,box,depth.shape)
    err=np.abs(estimate-depth)
    agree=mask&np.isfinite(depth)&(err<=tolerance)
    count=int(mask.sum());hit=int(agree.sum())
    return dict(expected_pixels=count,matching_pixels=hit,match_fraction=float(hit/max(1,count)),
        median_error_m=float(np.median(err[mask])) if count else None,
        passed=bool(count>=30 and hit>=30 and hit/count>=.65))
