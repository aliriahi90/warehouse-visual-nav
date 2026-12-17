"""Frozen context representation, actor cloning and shared PPO action interface."""
import numpy as np
import torch
from torch import nn
from warehouse_nav.models.policy import Policy
from warehouse_nav.data.temporal import ObservationHistory
from warehouse_nav.data.collection_v3 import relative_state
from .common import compose_action
from .ppo13_common import ARCH, VERSION, normalize_features, sha256


class FrozenContext:
    """Feature vector: learned current summary + measured waypoint/velocity.

    Identical offline and online projection. No teacher action, LiDAR, or
    generative decoder sample is passed to the direct PPO actor.
    """
    def __init__(self, checkpoint, device):
        self.device=device;self.sha=sha256(checkpoint)
        ck=torch.load(checkpoint,map_location="cpu",weights_only=True)
        self.config=ck["config"];self.training=ck.get("training",{})
        self.model=Policy(**self.config).to(device)
        self.model.load_state_dict(ck["model"]);self.model.eval().requires_grad_(False)
        self.history_mode=self.training.get("history_mode","past")
        self.history=ObservationHistory(self.model.history,self.model.history_stride,self.history_mode)
        self.dim=int(self.config.get("d",128))+4

    @torch.inference_mode()
    def encode(self,rgb,depth,state):
        rgb,depth,state=(x.to(self.device) for x in (rgb,depth,state))
        c=self.model.context(rgb,depth,state)
        current=state[:,-1] if state.ndim==3 else state
        z=torch.cat([c[:,0],current.float()],dim=-1)
        if z.shape[-1]!=self.dim or not torch.isfinite(z).all():raise RuntimeError("Nonfinite or invalid context")
        return z.cpu().numpy()

    def reset(self):
        self.history.reset()

    def observation(self,obs,pose,tracker):
        state=relative_state(pose,tracker.waypoint(pose),obs["state"][2:])
        self.history.append(obs["rgb"],obs["depth"],state)
        x=tuple(torch.as_tensor(v).unsqueeze(0) for v in self.history.inputs())
        return self.encode(*x)[0]


class Actor(nn.Module):
    """Exactly the SB3 tanh MLP mean architecture, independent of its critic."""
    def __init__(self,dim):
        super().__init__()
        self.hidden=nn.Sequential(nn.Linear(dim,ARCH[0]),nn.Tanh(),nn.Linear(ARCH[0],ARCH[1]),nn.Tanh())
        self.output=nn.Linear(ARCH[-1],2)
        for layer in self.hidden:
            if isinstance(layer,nn.Linear):nn.init.orthogonal_(layer.weight,gain=2**.5);nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.output.weight,gain=.01);nn.init.zeros_(self.output.bias)

    def forward(self,x):
        return self.output(self.hidden(x))

    def clipped(self,features):
        with torch.inference_mode():
            a=self(torch.as_tensor(features,dtype=torch.float32)).clamp(-1,1).numpy()
        if not np.isfinite(a).all():raise ValueError("Nonfinite BC actor command")
        return a


def actor_state(actor):
    return {k:v.detach().cpu().clone() for k,v in actor.state_dict().items()}


def assign_actor(policy,state,mode,dim):
    """Only actor is changed; critic, std and PPO optimizer stay fresh."""
    if mode not in ("scratch","warm","residual"):raise ValueError("Unknown arm")
    net=Actor(dim);net.load_state_dict(state)
    policy.mlp_extractor.policy_net.load_state_dict(net.hidden.state_dict())
    policy.action_net.load_state_dict(net.output.state_dict())
    if mode=="residual":
        with torch.no_grad():policy.action_net.weight.zero_();policy.action_net.bias.zero_()


class ActorBundle:
    def __init__(self,path,encoder):
        self.path=str(path);self.sha=sha256(path)
        b=torch.load(path,map_location="cpu",weights_only=True);self.meta=b["metadata"]
        if self.meta["version"]!=VERSION or self.meta["encoder_sha256"]!=encoder.sha or self.meta["feature_dim"]!=encoder.dim:
            raise ValueError("Actor bundle and representation mismatch")
        self.mean=b["mean"].numpy();self.scale=b["scale"].numpy()
        self.random=b["random_actor"];self.warm=b["warm_actor"]
        self.base=Actor(encoder.dim);self.base.load_state_dict(self.warm);self.base.eval().requires_grad_(False)
        normalize_features(np.zeros(encoder.dim,dtype=np.float32),self.mean,self.scale)

    def features(self,x):
        return normalize_features(x,self.mean,self.scale)

    def command(self,features,proposal,mode,scale=.2):
        if mode not in ("scratch","warm","residual"):raise ValueError("Unknown PPO arm")
        if mode=="residual":
            return compose_action(self.base.clipped(features),proposal,"residual",scale)
        return compose_action(np.zeros(2,dtype=np.float32),proposal,"direct",scale)
