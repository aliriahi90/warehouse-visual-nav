"""Training-only DAgger data, preserving the original expert validation split."""
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from .windows import window_pool
from .dagger import mixed_probabilities

class DaggerSequences(Dataset):
    def __init__(self,paths,base_path):
        self.index=[];self.episode_keys=[];scores=[]
        # No scenario reuse across expert data, validation and aggregation rounds.
        with h5py.File(base_path,"r") as f:
            if f.attrs.get("schema")=="warehouse-dagger-v1":raise ValueError("--data must be expert data")
            seen={int(g.attrs.get("seed",k.split("_")[-1])) for k,g in f.items() if k.startswith("episode_")}
        for path in paths:
            if Path(path).resolve()==Path(base_path).resolve():raise ValueError("Duplicate base data")
            with h5py.File(path,"r") as f:
                if f.attrs.get("schema")!="warehouse-dagger-v1":raise ValueError("Expected DAgger dataset")
                if any(k.startswith("pending_") for k in f):raise ValueError("Resume incomplete DAgger collection first")
                for key,g in sorted(f.items()):
                    if not key.startswith("episode_"):continue
                    seed=int(g.attrs["seed"])
                    if seed in seen:raise ValueError(f"Duplicate scenario seed {seed}")
                    seen.add(seed);starts,priority=window_pool(g,1)
                    self.episode_keys.append(f"{path}:{key}")
                    self.index.extend((str(path),key,int(t)) for t in starts);scores.extend(priority.tolist())
        self.window_scores=np.asarray(scores,dtype=np.float64)
        if not self.index:raise ValueError("No eligible DAgger labels")
    def __len__(self):return len(self.index)
    def __getitem__(self,i):
        path,k,t=self.index[i]
        with h5py.File(path,"r") as f:
            g=f[k];return tuple(torch.from_numpy(x) for x in (g["rgb"][t],g["depth"][t].astype(np.float32),g["state"][t],g["action"][t:t+1]))

