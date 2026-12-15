"""Episode-level train/validation split and auditable action chunks."""
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from .windows import episode_split,window_pool

class Sequences(Dataset):
    def __init__(self,path,split="train",horizon=10,seed=42,include_failed=False):
        if split not in ("train","val") or horizon<1:raise ValueError("Invalid split or horizon")
        self.path=str(path);self.horizon=horizon;self.index=[];scores=[]
        with h5py.File(path,"r") as f:
            if f.attrs.get("schema")=="warehouse-dagger-v1":raise ValueError("Use --dagger-data, not --data, for DAgger rounds")
            train,val=episode_split(f,seed)
            keys=train if split=="train" else val
            if include_failed and split=="train":
                keys=keys+sorted(k for k in f if k.startswith("episode_") and f[k].attrs.get("outcome") in ("collision","timeout","stagnation") and "valid_label" in f[k])
            self.episode_keys=list(keys)
            for key in keys:
                starts,priority=window_pool(f[key],horizon)
                self.index.extend((key,int(t)) for t in starts)
                scores.extend(priority.tolist())
        self.window_scores=np.asarray(scores,dtype=np.float64)
        if not self.index:raise ValueError(f"No valid {split} action chunks for horizon={horizon}")
    def __len__(self):return len(self.index)
    def __getitem__(self,i):
        k,t=self.index[i]
        with h5py.File(self.path,"r") as f:
            g=f[k];rgb=g["rgb"][t];depth=g["depth"][t].astype(np.float32);state=g["state"][t];a=g["action"][t:t+self.horizon]
        return tuple(torch.from_numpy(x) for x in (rgb,depth,state,a))
