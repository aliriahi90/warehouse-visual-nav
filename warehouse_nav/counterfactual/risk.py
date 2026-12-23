"""Action-conditioned risk head and same-data counterfactual objective."""
import torch
from torch import nn
import torch.nn.functional as F

class RiskNet(nn.Module):
    """Small RGB-D model for the fast pilot; no privileged geometry enters inputs."""
    def __init__(self,horizon=10,d=64):
        super().__init__();self.horizon=horizon
        self.encoder=nn.Sequential(nn.Conv2d(4,32,5,4,2),nn.GroupNorm(4,32),nn.SiLU(),
            nn.Conv2d(32,d,3,2,1),nn.GroupNorm(8,d),nn.SiLU(),nn.AdaptiveAvgPool2d((8,8)))
        self.state=nn.Linear(4,d);self.action=nn.Sequential(nn.Linear(horizon*2,d),nn.SiLU(),nn.Linear(d,d))
        self.pos=nn.Parameter(torch.randn(1,64,d)*.02)
        self.attn=nn.MultiheadAttention(d,4,batch_first=True)
        self.head=nn.Sequential(nn.Linear(2*d,d),nn.SiLU(),nn.Linear(d,1))
    def forward(self,rgb,depth,state,actions):
        # rgb/depth [B,H,W,C], state [B,4], actions [B,N,10,2]
        x=torch.cat([rgb.float().permute(0,3,1,2)/255.,depth.float().permute(0,3,1,2).clamp(0,20)/20.],1)
        tokens=self.encoder(x).flatten(2).transpose(1,2)+self.pos
        q=self.action(actions.flatten(2))+self.state(state.float()).unsqueeze(1)
        z,_=self.attn(q,tokens,tokens,need_weights=False)
        return self.head(torch.cat([q,z],-1)).squeeze(-1)

def objective(logits,risk,certain,rank_weight=1.,margin=1.):
    """Same images and candidate labels for both models; only ranking differs.
    Rank pairs only when reliable clearance labels switch from feasible to risky
    (or reverse). Includes original-hazard and original-control comparisons.
    """
    risk=risk.float();mask=certain.bool()
    bce=F.binary_cross_entropy_with_logits(logits,risk,reduction='none')
    bce=(bce*mask).sum()/mask.sum().clamp_min(1)
    diff=risk[:,1:]-risk[:,:1]
    switch=mask[:,1:]&mask[:,:1]&(diff.abs()>.5)
    signed=(logits[:,1:]-logits[:,:1])*diff
    rank=(F.relu(margin-signed)*switch).sum()/switch.sum().clamp_min(1)
    return bce+rank_weight*rank, {'bce':bce.detach(),'ranking':rank.detach(),'switches':switch.sum().detach()}
