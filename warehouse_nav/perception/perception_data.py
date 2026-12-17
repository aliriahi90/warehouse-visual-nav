"""Episode-scoped NumPy shard format; no simulator dependency."""
import json
from pathlib import Path
import numpy as np

FORMAT="traffic-rgbd-mask-v1"
FIELDS=("rgb","depth","mask","K","camera_pos","camera_quat","actor_xy","actor_velocity","step")

def write_sequence(root,name,frames,meta):
    root=Path(root);dest=root/name
    if not frames:raise ValueError("Empty perception sequence")
    dest.mkdir(exist_ok=False)
    arrays={k:np.stack([f[k] for f in frames]) for k in FIELDS}
    for key,value in arrays.items():np.save(dest/f"{key}.npy",value,allow_pickle=False)
    n=len(frames);positive=int(np.sum(arrays["mask"].reshape(n,-1).sum(1)>=12))
    return dict(name=name,frames=n,positive_frames=positive,**meta)

def read_manifest(path,role=None):
    path=Path(path);d=json.loads((path/"manifest.json").read_text())
    if d.get("format")!=FORMAT or d.get("complete") is not True:raise ValueError(f"Incomplete dataset: {path}")
    if role is not None and d.get("role")!=role:raise ValueError(f"Expected role {role}: {path}")
    if not d.get("sequences"):raise ValueError("No sequences")
    return d

def validate_splits(groups):
    seen={}
    for role,paths in groups.items():
        for path in paths:
            d=read_manifest(path,role)
            for seq in d["sequences"]:
                seed=int(seq["seed"])
                if seed in seen:raise ValueError(f"Duplicate episode/view seed {seed}: {seen[seed]}, {path}")
                seen[seed]=str(path)
    return seen
