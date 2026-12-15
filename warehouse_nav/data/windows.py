"""Episode-local action windows with explicit teacher-label validity."""
import numpy as np
from .diversity_sampler import compute_frame_scores, compute_window_scores

def window_pool(group, horizon, failed_tail=50):
    """Return aligned window starts and priorities, never crossing an episode.

    V3 multi-action labels are valid only for teacher-executed transitions.
    V2 uses the original successful-episode semantics.
    """
    dagger=group.attrs.get("collection_method")=="dagger"
    if dagger and horizon!=1:
        return np.array([],dtype=int),np.array([],dtype=float)
    actions=np.asarray(group["action"])
    n=len(actions)
    mask=np.ones(n,dtype=bool)
    if group.attrs["outcome"]!="success" and "valid_label" not in group:
        mask[:]=False
    if "valid_label" in group:
        mask &= np.asarray(group["valid_label"],dtype=bool)
        if horizon>1:
            mask &= np.isclose(actions,np.asarray(group["executed_action"]),atol=1e-6,rtol=0).all(axis=1)
        if not dagger and group.attrs["outcome"]!="success":
            mask[max(0,n-failed_tail):]=False
    if "sampling_priority" in group:
        scores=np.asarray(group["sampling_priority"])
    elif all(k in group for k in ("pose","lidar")):
        scores=compute_frame_scores(actions,group["pose"],lidar=group["lidar"])
    else:
        scores=np.zeros(n)
    priorities,starts=compute_window_scores(scores,horizon,mask)
    return starts,priorities

def episode_split(file,seed=42):
    keys=sorted(k for k in file if k.startswith("episode_") and file[k].attrs.get("outcome")=="success")
    if len(keys)<2:raise ValueError("Need at least two successful episodes")
    np.random.default_rng(seed).shuffle(keys)
    n=max(1,int(.2*len(keys)))
    return keys[n:],keys[:n]
