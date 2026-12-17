"""Small trainable RGB-D segmentation model; no pretrained weights required."""
import torch
from torch import nn
import torch.nn.functional as F

VERSION="rgbd-unet-small-v1"

def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU(),
                         nn.Conv2d(b,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU())

class RGBDMaskNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1=block(4,16);self.e2=block(16,32);self.e3=block(32,64);self.mid=block(64,96)
        self.d3=block(96+64,64);self.d2=block(64+32,32);self.d1=block(32+16,16)
        self.out=nn.Conv2d(16,1,1)
    def forward(self,x):
        a=self.e1(x);b=self.e2(F.max_pool2d(a,2));c=self.e3(F.max_pool2d(b,2));d=self.mid(F.max_pool2d(c,2))
        def fuse(x,skip,layer):return layer(torch.cat([F.interpolate(x,size=skip.shape[-2:],mode="bilinear",align_corners=False),skip],1))
        return self.out(fuse(fuse(fuse(d,c,self.d3),b,self.d2),a,self.d1))

def rgbd_tensor(rgb,depth):
    rgb=rgb.float().permute(0,3,1,2)/255.
    depth=torch.nan_to_num(depth.float(),nan=20.,posinf=20.,neginf=20.).clamp(0.,20.).permute(0,3,1,2)/20.
    return torch.cat([rgb,depth],1)

def segmentation_loss(logits,mask):
    positive=mask.sum()
    weight=((mask.numel()-positive)/positive.clamp_min(1)).clamp(1,12)
    bce=F.binary_cross_entropy_with_logits(logits,mask,pos_weight=weight)
    prob=logits.sigmoid()
    dice=(2*(prob*mask).sum()+1)/(prob.sum()+positive+1)
    return bce+1-dice

class LearnedMaskDetector:
    def __init__(self,checkpoint,device="cuda:0"):
        self.device=torch.device(device)
        ck=torch.load(checkpoint,map_location=self.device,weights_only=True)
        if ck.get("version")!=VERSION:raise ValueError("Incompatible RGB-D checkpoint")
        self.model=RGBDMaskNet().to(self.device);self.model.load_state_dict(ck["model"]);self.model.eval()
        self.threshold=float(ck["threshold"])
    @torch.inference_mode()
    def mask(self,rgb,depth):
        x=rgbd_tensor(torch.as_tensor(rgb,device=self.device).unsqueeze(0),torch.as_tensor(depth,device=self.device).unsqueeze(0))
        return (self.model(x).sigmoid()[0,0]>=self.threshold).cpu().numpy()
    def detect(self,rgb,depth,K,pos,q):
        from .rgbd_tracker import detection_from_mask
        mask=self.mask(rgb,depth)
        return detection_from_mask(mask,depth,K,pos,q),mask
