import torch
from torch import nn
import torch.nn.functional as F

class Policy(nn.Module):
    def __init__(self,backbone='cnn',head='flow',horizon=10,d=128):
        super().__init__(); self.backbone=backbone; self.head=head; self.horizon=horizon
        if backbone=='dinov2':
            from transformers import AutoModel
            self.rgb=AutoModel.from_pretrained('facebook/dinov2-small'); self.rgb.requires_grad_(False); self.rgb.eval(); self.proj=nn.Linear(384,d)
        elif backbone=='state': self.rgb=nn.Identity(); self.proj=nn.Identity()
        else: self.rgb=self.conv(3,d); self.proj=nn.Identity()
        self.depth=nn.Identity() if backbone=='state' else self.conv(1,d); self.state=nn.Linear(4,d); self.attn=nn.MultiheadAttention(d,4,batch_first=True); self.pos=nn.Parameter(torch.randn(1,256,d)*.02); self.query=nn.Parameter(torch.randn(1,horizon,d)*.02)
        self.decoder=nn.TransformerDecoder(nn.TransformerDecoderLayer(d,4,4*d,batch_first=True,dropout=0),2); self.out=nn.Linear(d,2); self.noisy=nn.Linear(2,d); self.time=nn.Sequential(nn.Linear(1,d),nn.SiLU(),nn.Linear(d,d)); self.posterior=nn.Sequential(nn.Linear(d+2*horizon,d),nn.SiLU(),nn.Linear(d,32)); self.latent=nn.Linear(16,d)
    @staticmethod
    def conv(c,d): return nn.Sequential(nn.Conv2d(c,32,5,4,2),nn.ReLU(),nn.Conv2d(32,d,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d((16,16)))
    def context(self,rgb,depth,state):
        if self.backbone=='state':
            # Only the robot-frame waypoint and measured velocity are used.
            # Keep a comparable temporal decoder and head, not a vision encoder.
            return self.state(state.float()).unsqueeze(1)
        x=rgb.permute(0,3,1,2).float()/255; y=depth.permute(0,3,1,2).float()/20
        if self.backbone=='dinov2':
            self.rgb.eval(); x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
            with torch.no_grad(): x=self.rgb(pixel_values=x).last_hidden_state[:,1:]
        else: x=self.rgb(x).flatten(2).transpose(1,2)
        tokens=self.proj(x)+self.depth(y).flatten(2).transpose(1,2)+self.pos
        q=self.state(state.float()).unsqueeze(1); z=self.attn(q,tokens,tokens,need_weights=False)[0]+q
        return torch.cat([z,tokens],1)
    def decode(self,c,x=None,t=None,z=None):
        q=self.query.expand(c.shape[0],-1,-1)
        if x is not None: q=q+self.noisy(x)+self.time(t[:,None,None])
        if z is not None: q=q+self.latent(z)[:,None]
        return self.out(self.decoder(q,c))
    def loss(self,rgb,depth,state,a):
        c=self.context(rgb,depth,state)
        if self.head=='flow':
            n=torch.randn_like(a); t=torch.rand(len(a),device=a.device); x=n+(a-n)*t[:,None,None]; return F.mse_loss(self.decode(c,x,t),a-n)
        if self.head=='cvae':
            mu,lv=self.posterior(torch.cat([c[:,0],a.flatten(1)],1)).chunk(2,1); lv=lv.clamp(-10,5); z=mu+torch.randn_like(mu)*(lv*.5).exp(); return F.l1_loss(self.decode(c,z=z).tanh(),a)+.01*(-.5*(1+lv-mu.square()-lv.exp()).mean())
        return F.mse_loss(self.decode(c).tanh(),a)
    def sample(self,rgb,depth,state,steps=8):
        return self.sample_from_context(self.context(rgb,depth,state),steps)
    def sample_from_context(self,c,steps=8):
        b=len(c)
        if self.head=='flow':
            x=torch.randn(b,self.horizon,2,device=c.device)
            for i in range(steps): x=x+self.decode(c,x,c.new_full((b,),i/steps))/steps
            return x.clamp(-1,1)
        if self.head=='cvae': return self.decode(c,z=torch.randn(b,16,device=c.device)).tanh()
        return self.decode(c).tanh()
