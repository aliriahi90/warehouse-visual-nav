"""Episode-level train/validation split and auditable action chunks."""
import h5py
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset
from .windows import episode_split,window_pool
from .temporal import history_indices,read_history

class Sequences(Dataset):
    def __init__(self,path,split="train",horizon=10,seed=42,include_failed=False,extra_paths=(),history=1,history_stride=1,history_mode="past"):
        if split not in ("train","val") or horizon<1:raise ValueError("Invalid split or horizon")
        if split!="train" and extra_paths:raise ValueError("Extra expert data is train-only")
        history_indices(0,history,history_stride,history_mode)
        self.history=history;self.history_stride=history_stride;self.history_mode=history_mode
        self.path=str(path);self.horizon=horizon;self.index=[];scores=[];self.episode_keys=[]
        seen=set()
        def add(f,source,keys,extra=False):
            for key in keys:
                g=f[key]
                if history>1:
                    if "time" not in g:raise ValueError("Temporal training requires V3 timestamps")
                    times=np.asarray(g["time"])
                    if times.shape!=(len(g["action"]),) or not np.isfinite(times).all() or not np.allclose(np.diff(times),.1,atol=1e-4,rtol=0):
                        raise ValueError(f"Non-contiguous 10 Hz timestamps in {key}")
                starts,priority=window_pool(g,horizon)
                self.index.extend((str(source),key,int(t)) for t in starts)
                scores.extend(priority.tolist())
                self.episode_keys.append(f"{source}:{key}" if extra else key)
        def check(f):
            if f.attrs.get("schema")=="warehouse-dagger-v1":raise ValueError("Use --dagger-data for DAgger")
            if any(k.startswith("pending_") for k in f):raise ValueError("Incomplete dataset; resume collection")
            seeds=[int(g.attrs.get("seed",k.split("_")[-1])) for k,g in f.items() if k.startswith("episode_")]
            if len(set(seeds))!=len(seeds) or seen.intersection(seeds):raise ValueError("Duplicate episode seed across expert datasets")
            seen.update(seeds)
        def failed(f):
            return sorted(k for k in f if k.startswith("episode_") and f[k].attrs.get("outcome") in ("collision","timeout","stagnation") and "valid_label" in f[k])
        with h5py.File(path,"r") as f:
            check(f);train,val=episode_split(f,seed)
            keys=train if split=="train" else val
            if include_failed and split=="train":keys=keys+failed(f)
            add(f,path,keys)
        for extra in extra_paths:
            if Path(extra).resolve()==Path(path).resolve():raise ValueError("Duplicate expert file")
            with h5py.File(extra,"r") as f:
                check(f);before=len(self.index);keys=sorted(k for k in f if k.startswith("episode_") and f[k].attrs.get("outcome")=="success")
                if include_failed:keys+=failed(f)
                add(f,extra,keys,True)
                if len(self.index)==before:raise ValueError(f"No eligible extra expert windows in {extra}")
        self.window_scores=np.asarray(scores,dtype=np.float64)
        if not self.index:raise ValueError(f"No valid {split} action chunks for horizon={horizon}")
    def __len__(self):return len(self.index)
    def __getitem__(self,i):
        path,k,t=self.index[i]
        with h5py.File(path,"r") as f:
            g=f[k];a=g["action"][t:t+self.horizon]
            if self.history==1:
                rgb=g["rgb"][t];depth=g["depth"][t].astype(np.float32);state=g["state"][t]
            else:
                idx=history_indices(t,self.history,self.history_stride,self.history_mode)
                rgb=read_history(g["rgb"],idx);depth=read_history(g["depth"],idx).astype(np.float32);state=read_history(g["state"],idx)
        return tuple(torch.from_numpy(x) for x in (rgb,depth,state,a))
