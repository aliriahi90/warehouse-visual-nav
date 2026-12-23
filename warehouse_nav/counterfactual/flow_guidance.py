"""Development-only risk-guided flow inference. Frozen models; no safety guarantees."""
import numpy as np

def brake_bank(base):
    """Same candidate budget: retain first half, speed-scale copies of first half."""
    a=np.asarray(base,dtype=np.float32)
    if a.ndim!=3 or a.shape[1:]!=(10,2) or len(a)%2 or len(a)<4:
        raise ValueError('Expected even [K>=4,10,2]')
    if not np.isfinite(a).all() or np.abs(a).max()>1.00001:raise ValueError('Invalid actions')
    k=len(a)//2; b=a[:k].copy()
    scales=np.resize(np.array([0.,.25,.5,.75],np.float32),k)
    b[:,:,0]=np.maximum(b[:,:,0],0)*scales[:,None]
    # zero command means request stop, not physically instantaneous stop.
    b[scales==0]=0.
    return np.concatenate((a[:k],b),axis=0)

def project_rms(x,reference,radius):
    """Per-candidate RMS trust ball around the same-noise unguided state."""
    import torch
    delta=x-reference
    rms=delta.square().mean(dim=(-2,-1),keepdim=True).sqrt()
    return reference+delta*(radius/rms.clamp_min(1e-12)).clamp(max=1.)

def command_projection(x):
    import torch
    return torch.stack((x[...,0].clamp(0,1), x[...,1].clamp(-1,1)),dim=-1)

def clip_gradient(g,max_rms=1.):
    rms=g.square().mean(dim=(-2,-1),keepdim=True).sqrt()
    return g*(max_rms/rms.clamp_min(1e-12)).clamp(max=1.)

class CachedCritic:
    """Observation tokens cached once; parameters frozen, gradients only to actions."""
    def __init__(self,model,rgb,depth,state):
        import torch
        self.model=model.eval().requires_grad_(False)
        with torch.no_grad():
            x=torch.cat([rgb.float().permute(0,3,1,2)/255.,
                    depth.float().permute(0,3,1,2).clamp(0,20)/20.],1)
            self.tokens=self.model.encoder(x).flatten(2).transpose(1,2)+self.model.pos
            self.state=self.model.state(state.float()).unsqueeze(1)
    def logits(self,bank):
        q=self.model.action(bank.flatten(2))+self.state
        # Explicit attention weights path retains action-input gradients.
        z,_=self.model.attn(q,self.tokens,self.tokens,need_weights=True)
        import torch
        return self.model.head(torch.cat([q,z],-1)).squeeze(-1)
    def scores(self,bank):
        import torch
        with torch.no_grad():return self.logits(bank).sigmoid()
    def gradient(self,endpoint):
        import torch
        import torch.nn.functional as F
        with torch.enable_grad():
            a=endpoint.detach().requires_grad_(True)
            loss=F.softplus(self.logits(a)).sum()
            g=torch.autograd.grad(loss,a)[0].detach()
        if not torch.isfinite(g).all():raise RuntimeError('Nonfinite risk gradient')
        return clip_gradient(g)

def flow_trace(policy,context,noise,steps):
    """[views,K,10,2] shared-noise bank, standard Phase11 Euler sampler."""
    import torch
    b,k=noise.shape[:2];t,d=context.shape[1:]
    cc=context[:,None].expand(b,k,t,d).reshape(b*k,t,d)
    x=noise.clone();trace=[x.clone()]
    with torch.no_grad():
        for i in range(steps):
            v=policy.decode(cc,x.reshape(b*k,10,2),cc.new_full((b*k,),i/steps)).reshape_as(x)
            x=x+v/steps
            if not torch.isfinite(x).all():raise RuntimeError('Nonfinite flow state')
            trace.append(x.clone())
    return cc,trace

def guided_flow(policy,cc,trace,critic,strength=1.,radius=.30,start_fraction=.5):
    """Heuristic endpoint-proxy guidance, no differentiation through vector field.

    For t >= start_fraction, score clean projected endpoint x+(1-t)*v,
    subtract its clipped risk-energy gradient from the Euler drift, then project
    onto a same-noise reference trust ball. Not exact conditional flow matching.
    """
    import torch
    steps=len(trace)-1;b,k=trace[0].shape[:2]
    x=trace[0].clone()
    for i in range(steps):
        t=i/steps
        with torch.no_grad():
            v=policy.decode(cc,x.reshape(b*k,10,2),cc.new_full((b*k,),t)).reshape_as(x)
        nxt=x+v/steps
        if t>=start_fraction and strength>0:
            endpoint=command_projection(x+(1-t)*v)
            g=critic.gradient(endpoint)
            nxt=project_rms(nxt-strength*g/steps,trace[i+1],radius)
        if not torch.isfinite(nxt).all():raise RuntimeError('Nonfinite guided state')
        x=nxt.detach()
    # Zero strength reproduces original flow exactly including rare reverse.
    return command_projection(x) if strength>0 else x.clamp(-1,1)

def optimize_endpoint(base,critic,steps,strength=1.,radius=.30,flow_steps=8):
    """Matched late-gradient count, direct post-generation optimization control."""
    x=command_projection(base).detach()
    for _ in range(steps):
        x=command_projection(project_rms(x-strength*critic.gradient(x)/flow_steps,base,radius)).detach()
    return x
