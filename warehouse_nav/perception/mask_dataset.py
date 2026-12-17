"""Memory-mapped training dataset, split at collection sequence level."""
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset
from .perception_data import read_manifest

class MaskDataset(Dataset):
    def __init__(self,roots,role):
        self.sequences=[];self.index=[];self.positive=[]
        for root in roots:
            root=Path(root);manifest=read_manifest(root,role)
            for row in manifest["sequences"]:
                s={k:np.load(root/row["name"]/f"{k}.npy",mmap_mode="r",allow_pickle=False) for k in ("rgb","depth","mask")}
                if len(s["rgb"])!=row["frames"] or not all(len(x)==row["frames"] for x in s.values()):raise ValueError("Invalid array length")
                j=len(self.sequences);self.sequences.append(s)
                self.index.extend((j,i) for i in range(row["frames"]))
                self.positive.extend(bool(m.sum()>=12) for m in s["mask"])
        if not self.index:raise ValueError("Empty dataset")
    def __len__(self):return len(self.index)
    def __getitem__(self,i):
        j,k=self.index[i];s=self.sequences[j]
        return tuple(np.array(s[x][k],copy=True) for x in ("rgb","depth","mask"))
