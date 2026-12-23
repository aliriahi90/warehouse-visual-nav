"""Small conditional action-bridge predictor, frozen-original-policy repair."""
import torch
from torch import nn

METHODS=('direct','bridge','paired_bridge')
class RepairNet(nn.Module):
    def __init__(self,d=64):
        super().__init__()
        self.image=nn.Sequential(nn.Conv2d(4,32,5,4,2),nn.GroupNorm(4,32),nn.SiLU(),
            nn.Conv2d(32,d,3,2,1),nn.GroupNorm(8,d),nn.SiLU(),nn.AdaptiveAvgPool2d((8,8)))
        self.pos=nn.Parameter(torch.randn(1,64,d)*.02)
        self.state=nn.Linear(4,d)
        self.query=nn.Sequential(nn.Linear(41,d),nn.SiLU(),nn.Linear(d,d))
        self.attn=nn.MultiheadAttention(d,4,batch_first=True)
        self.head=nn.Sequential(nn.Linear(2*d,d),nn.SiLU(),nn.Linear(d,20))
    def context(self,rgb,depth,state):
        x=torch.cat([rgb.float().permute(0,3,1,2)/255.,depth.float().permute(0,3,1,2).clamp(0,20)/20.],1)
        return self.image(x).flatten(2).transpose(1,2)+self.pos,self.state(state.float()).unsqueeze(1)
    def velocity(self,ctx,source,x,t):
        tokens,st=ctx
        q=self.query(torch.cat([source.flatten(2),x.flatten(2),t[:,None,None].expand(-1,source.shape[1],1)],dim=-1))+st
        z,_=self.attn(q,tokens,tokens,need_weights=False)
        return self.head(torch.cat([q,z],dim=-1)).reshape_as(source)
    @torch.no_grad()
    def repair(self,rgb,depth,state,source,method,steps=4):
        if method not in METHODS or steps<1:raise ValueError('Invalid method/steps')
        ctx=self.context(rgb,depth,state);x=source.clone()
        n=1 if method=='direct' else steps
        for j in range(n):
            x=x+self.velocity(ctx,source,x,x.new_full((len(x),),j/n))/n
        # Same signed normalized domain as the original frozen flow.
        return x.clamp(-1,1)

def masked_average(q,m):
    return (q*m).sum()/m.sum().clamp_min(1)

def loss_for(model,b,method,times,paired_weight=1.):
    rgb,depth,state,src,target,valid,risk,certain=b
    n=src.shape[0];k=src.shape[2]
    if method not in METHODS or times.shape!=(n,):raise ValueError('Invalid method/time')
    if not torch.allclose(src[:,:,:8],src[:,:1,:8].expand(-1,3,-1,-1,-1),atol=1e-7,rtol=0):
        raise ValueError('Shared proposals not identical')
    ctx=model.context(rgb.flatten(0,1),depth.flatten(0,1),state[:,None].expand(-1,3,-1).reshape(n*3,4))
    t=torch.zeros_like(times) if method=='direct' else times
    t3=t[:,None].expand(-1,3).reshape(n*3)
    source=src.reshape(n*3,k,10,2);goal=target.reshape_as(source)
    x=source+(goal-source)*t3[:,None,None,None]
    pred=model.velocity(ctx,source,x,t3)
    mse=(pred-(goal-source)).square().mean((-1,-2)).reshape(n,3,k)
    weights=valid.float()*(1+(risk.bool()|~certain.bool()).float())
    base=masked_average(mse,weights)
    pair=base.new_zeros(())
    if method!='direct':
        # Same extra forward for both bridge arms, but only paired_bridge adds loss.
        endpoint=(source+model.velocity(ctx,source,source,t3.new_zeros(n*3))).reshape_as(src)
        # Shared proposals A and B; their flow target difference captures action
        # correction changes induced by environment, rather than view-independent bias.
        pred_diff=endpoint[:,[1,2,2],:8]-endpoint[:,[0,0,1],:8]
        true_diff=target[:,[1,2,2],:8]-target[:,[0,0,1],:8]
        mask=valid[:,[1,2,2],:8].bool()&valid[:,[0,0,1],:8].bool()
        mask=mask&(true_diff.square().mean((-1,-2)).sqrt()>.03)
        pair=masked_average((pred_diff-true_diff).square().mean((-1,-2)),mask.float())
    return base+(paired_weight*pair if method=='paired_bridge' else 0),base.detach(),pair.detach()
