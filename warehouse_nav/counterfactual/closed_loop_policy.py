"""Frozen candidate policies: RGB-D + local goal + measured velocity only."""
import numpy as np
from .flow_rerank import rank_index,progress_for_actions,first_action_medoid
from .flow_guidance import CachedCritic,flow_trace,brake_bank,guided_flow,optimize_endpoint

METHODS=('flow_medoid','unguided_caei','brake_mix_caei','posthoc_caei','guided_caei','direct','bridge','paired_bridge')
REPAIR_METHODS=('direct','bridge','paired_bridge')
SAMPLES=16
FLOW_STEPS=8
REPAIR_STEPS=4
RISK_WEIGHT=2.
NOISE_SEED=19042

def noise_for(seed,step):
    return np.random.default_rng([NOISE_SEED,seed,step]).standard_normal((1,SAMPLES,10,2)).astype(np.float32)

class CandidatePolicy:
    def __init__(self,flow,risk,repairs,device):
        self.flow=flow.eval().requires_grad_(False)
        self.risk=risk.eval().requires_grad_(False)
        self.repairs={m:r.eval().requires_grad_(False) for m,r in repairs.items()}
        self.device=device
    def choose(self,method,rgb,depth,state,seed,step):
        import torch
        if method not in METHODS:raise ValueError(method)
        image=torch.as_tensor(rgb,device=self.device).unsqueeze(0)
        dep=torch.as_tensor(depth,device=self.device).unsqueeze(0)
        s=torch.as_tensor(state,device=self.device).unsqueeze(0)
        noise=torch.from_numpy(noise_for(seed,step)).to(self.device)
        with torch.no_grad():context=self.flow.context(image,dep,s)
        cc,trace=flow_trace(self.flow,context,noise,FLOW_STEPS)
        base=trace[-1].clamp(-1,1)
        bank=base
        if method=='brake_mix_caei':
            bank=torch.from_numpy(brake_bank(base[0].cpu().numpy())[None]).to(self.device)
        elif method in REPAIR_METHODS:
            src=base[:,:8]
            bank=torch.cat([src,self.repairs[method].repair(image,dep,s,src,method,REPAIR_STEPS)],dim=1)
        elif method in ('posthoc_caei','guided_caei'):
            cached=CachedCritic(self.risk,image,dep,s)
            if method=='posthoc_caei':bank=optimize_endpoint(base,cached,4,1.,.30,FLOW_STEPS)
            else:bank=guided_flow(self.flow,cc,trace,cached,1.,.30,.5)
        with torch.no_grad():
            scores=self.risk(image,dep,s,bank).sigmoid()[0].cpu().numpy()
        arr=bank[0].detach().cpu().numpy()
        if arr.shape!=(SAMPLES,10,2) or not np.isfinite(arr).all() or not np.isfinite(scores).all():raise RuntimeError('Invalid candidate bank')
        prog=progress_for_actions(state,arr)
        idx=first_action_medoid(arr) if method=='flow_medoid' else rank_index(prog,scores,RISK_WEIGHT)
        return arr[idx,0].copy(),dict(index=idx,predicted_risk=float(scores[idx]),predicted_progress=float(prog[idx]),
             mean_candidate_risk=float(scores.mean()),repair_selected=bool(method in REPAIR_METHODS and idx>=8))
