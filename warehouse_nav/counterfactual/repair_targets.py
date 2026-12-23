"""Analytic training targets for action repair. Never used at inference."""
import numpy as np
from .geometry import labels
from .flow_guidance import brake_bank

def construct_targets(pose,velocity,goal,sources,lattice,obstacles,distance_weight=.25):
    """Use only training-scene geometry. Keep reliable-safe sources unchanged.

    For other sources choose a reliable feasible high-progress nearby action
    from the common pool (sources, existing lattice, braking augmentation).
    No safe option => mask source out, never invent a feasible label.
    """
    pose,velocity,goal=(np.asarray(z,dtype=float) for z in (pose,velocity,goal))
    src=np.asarray(sources,np.float32);lat=np.asarray(lattice,np.float32)
    if src.shape!=(16,10,2) or lat.shape!=(16,10,2):raise ValueError('Expected 16x10x2 banks')
    pool=np.concatenate([src,lat,brake_bank(src)],axis=0)
    lab=labels(pose,velocity,goal,pool,obstacles)
    r=lab['risk'].astype(bool);c=lab['certain'].astype(bool);safe=c&(~r)
    target=src.copy();valid=np.zeros(16,np.uint8);choice=np.full(16,-1,np.int32)
    for j in range(16):
        if safe[j]:ix=j
        elif safe.any():
            dist=np.sqrt(((pool-src[j])**2).mean(axis=(1,2)))
            ix=int(np.argmax(np.where(safe,lab['progress']-distance_weight*dist,-np.inf)))
        else:continue
        target[j]=pool[ix];valid[j]=1;choice[j]=ix
    return dict(target=target,valid=valid,source_risk=r[:16].astype(np.uint8),
                source_certain=c[:16].astype(np.uint8),target_index=choice)
