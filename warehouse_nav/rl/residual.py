"""Shared frozen BC feature/command interface for training and evaluation."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from warehouse_nav.models.policy import Policy
from warehouse_nav.data.collection_v3 import relative_state
from warehouse_nav.planning.dwa import Expert
from .common import compose_action

def checkpoint_sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

class FrozenBC:
    def __init__(self,checkpoint,device):
        self.device=device;self.sha=checkpoint_sha(checkpoint)
        ck=torch.load(checkpoint,map_location=device,weights_only=True)
        self.config=ck["config"]
        if self.config["head"]!="deterministic":raise ValueError("PPO v2 pilot requires deterministic BC base")
        self.model=Policy(**self.config).to(device);self.model.load_state_dict(ck["model"]);self.model.eval().requires_grad_(False)
        self.dim=int(self.config.get("d",128))+6
    def features(self,obs,pose,tracker):
        state=relative_state(pose,tracker.waypoint(pose),obs["state"][2:])
        x=[torch.as_tensor(a,device=self.device).unsqueeze(0) for a in (obs["rgb"],obs["depth"],state)]
        with torch.inference_mode():
            c=self.model.context(*x);command=self.model.sample_from_context(c)[0,0].cpu().numpy()
            context=c[0,0].cpu().numpy()
        f=np.concatenate([context,state,command]).astype(np.float32)
        if f.shape!=(self.dim,) or not np.isfinite(f).all():raise RuntimeError("Invalid frozen context")
        return f,command.astype(np.float32)
