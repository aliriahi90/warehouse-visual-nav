"""Checkpoint-compatible proposal sampling; encoder context is computed once per member."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from warehouse_nav.models.policy import Policy
from .statistics import SCORE_VERSION,candidate_statistics

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

class Predictor:
    def __init__(self,checkpoints,device,samples=6,flow_steps=8):
        self.device=device;self.models=[];self.metadata=[];self.horizon=None
        if samples<2 or flow_steps<1 or not checkpoints:raise ValueError("Invalid sampling configuration")
        hashes=[sha256(p) for p in checkpoints]
        if len(set(hashes))!=len(hashes):raise ValueError("Duplicate checkpoint contents")
        config=None
        for path in checkpoints:
            ck=torch.load(path,map_location="cpu",weights_only=True)
            cfg=ck["config"]
            if config is None:config=cfg
            if cfg!=config:raise ValueError("Ensemble checkpoints must share architecture and horizon")
            if cfg["backbone"]=="state":raise ValueError("Use a visual checkpoint for this experiment")
            if cfg["head"]=="deterministic" and len(checkpoints)<2:
                raise ValueError("Deterministic disagreement requires two or more independently trained checkpoints")
            if cfg["head"]!="deterministic" and len(checkpoints)!=1:
                raise ValueError("Use one generative model or a deterministic ensemble")
            model=Policy(**cfg);model.load_state_dict(ck["model"]);model.to(device).eval()
            self.models.append(model);self.metadata.append(ck.get("training",{}))
            del ck
        if config["head"]=="deterministic":
            seeds=[m.get("seed") for m in self.metadata]
            if None in seeds or len(set(seeds))!=len(seeds):
                raise ValueError("Deterministic ensemble requires distinct recorded training seeds")
        self.config=config;self.horizon=config["horizon"];self.samples=samples;self.flow_steps=flow_steps
        self.identity=dict(score_version=SCORE_VERSION,architecture=config,checkpoint_sha256=hashes,
                           samples=len(checkpoints) if config["head"]=="deterministic" else samples,
                           flow_steps=flow_steps if config["head"]=="flow" else None,
                           kind="ensemble_disagreement" if config["head"]=="deterministic" else "generative_dispersion")

    @torch.inference_mode()
    def predict(self,rgb,depth,state):
        rgb,depth,state=(torch.as_tensor(x,device=self.device) for x in (rgb,depth,state))
        proposals=[]
        for m in self.models:
            c=m.context(rgb,depth,state)
            if m.head=="deterministic":
                proposals.append(m.sample_from_context(c,self.flow_steps)[:,0,None,:])
            else:
                b,t,d=c.shape;k=self.samples
                cc=c[:,None].expand(b,k,t,d).reshape(b*k,t,d)
                a=m.sample_from_context(cc,self.flow_steps).reshape(b,k,self.horizon,2)
                proposals.append(a[:,:,0,:])
        a=torch.cat(proposals,dim=1).cpu().numpy()
        # Preserve per-row fail-closed behavior if a model emits NaN/Inf.
        good=np.isfinite(a).all((1,2)) & (np.abs(a)<=1.00001).all((1,2))
        action=np.full((len(a),2),np.nan,np.float32);score=np.full(len(a),np.inf)
        if good.any():action[good],score[good]=candidate_statistics(a[good])
        return action,score

def validate_calibration(calibration,predictor):
    if calibration.get("predictor")!=predictor.identity:raise ValueError("Calibration does not match checkpoint(s) or sample settings")
    threshold=float(calibration["metrics"]["selected"]["threshold"])
    if not np.isfinite(threshold) or threshold<0:raise ValueError("Invalid calibration threshold")
    return threshold
