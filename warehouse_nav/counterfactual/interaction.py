"""Bidirectional risk interaction objective; no geometry is a model input."""
import torch
import torch.nn.functional as F

METHODS=('bce','nominal_cf','directional_cf','interaction_cf')

def opposing_masks(risk,certain):
    """Require all three labels certain and nominal feasible for both groups."""
    r=risk.bool();c=certain.bool().all(dim=1)&(~r[:,0])
    pos=c&r[:,1]&(~r[:,2]); neg=c&(~r[:,1])&r[:,2]
    bidir=pos.any(dim=1)&neg.any(dim=1)
    return pos&bidir[:,None],neg&bidir[:,None]

def _fixture_mean(values,mask):
    dims=tuple(range(1,values.ndim))
    n=mask.sum(dim=dims)
    means=(values*mask).sum(dim=dims)/n.clamp_min(1)
    return means.sum()/(n>0).sum().clamp_min(1)

def interaction_terms(logits,risk,certain,margin=1.):
    r=risk.float(); c=certain.bool()
    bce=F.binary_cross_entropy_with_logits(logits,r,reduction='none')
    bce=(bce*c).sum()/c.sum().clamp_min(1)
    diff=r[:,1:]-r[:,:1]
    switch=c[:,1:]&c[:,:1]&(diff.abs()>.5)
    signed=(logits[:,1:]-logits[:,:1])*diff
    nominal=(F.relu(margin-signed)*switch).sum()/switch.sum().clamp_min(1)
    pos,neg=opposing_masks(r,c)
    delta=logits[:,1]-logits[:,2]
    # Directional reference: each switched action must change in the right direction.
    directional=_fixture_mean(F.relu(margin-delta)*pos+F.relu(margin+delta)*neg,pos|neg)
    # Difference of differences: a risky in A / safe in B, b the reverse.
    # Pure view-wise and action-wise additive logit terms cancel exactly.
    dd=delta[:,:,None]-delta[:,None,:]
    pairmask=pos[:,:,None]&neg[:,None,:]
    interaction=_fixture_mean(F.relu(margin-dd/2),pairmask)
    return dict(bce=bce,nominal=nominal,directional=directional,interaction=interaction,
                bidirectional_fixtures=(pos.any(1)).sum(),interaction_pairs=pairmask.sum())

def objective(logits,risk,certain,method,rank_weight=1.,extra_weight=1.,margin=1.):
    if method not in METHODS:raise ValueError(method)
    t=interaction_terms(logits,risk,certain,margin)
    loss=t['bce']
    if method!='bce':loss=loss+rank_weight*t['nominal']
    if method=='directional_cf':loss=loss+extra_weight*t['directional']
    if method=='interaction_cf':loss=loss+extra_weight*t['interaction']
    return loss,t
