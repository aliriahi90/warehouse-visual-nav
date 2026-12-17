"""Train an RGB-D segmentation baseline; validate on separate collection shards."""
import argparse,json,hashlib
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument("--train",nargs="+",required=True);p.add_argument("--val",nargs="+",required=True)
    p.add_argument("--output",required=True);p.add_argument("--epochs",type=int,default=12);p.add_argument("--batch",type=int,default=8)
    p.add_argument("--samples-per-epoch",type=int,default=2000);p.add_argument("--seed",type=int,default=42);p.add_argument("--device",default="cuda:0")
    a=p.parse_args()
    if min(a.epochs,a.batch,a.samples_per_epoch)<1:p.error("Invalid budget")
    import numpy as np
    import torch
    from torch.utils.data import DataLoader,WeightedRandomSampler
    from warehouse_nav.perception.perception_data import validate_splits
    from warehouse_nav.perception.mask_dataset import MaskDataset
    from warehouse_nav.perception.mask_model import RGBDMaskNet,VERSION,rgbd_tensor,segmentation_loss
    validate_splits({"train":a.train,"val":a.val})
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    torch.manual_seed(a.seed);device=torch.device(a.device)
    train,val=MaskDataset(a.train,"train"),MaskDataset(a.val,"val")
    positive=np.array(train.positive)
    if not positive.any() or positive.all():raise ValueError("Need mixed positive/negative training frames")
    weights=np.where(positive,.5/positive.sum(),.5/(~positive).sum())
    sampler=WeightedRandomSampler(weights,a.samples_per_epoch,replacement=True,generator=torch.Generator().manual_seed(a.seed))
    train_loader=DataLoader(train,batch_size=a.batch,sampler=sampler,num_workers=0)
    val_loader=DataLoader(val,batch_size=a.batch,shuffle=False,num_workers=0)
    model=RGBDMaskNet().to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4)
    history=[];best=-1.
    meta=dict(version=VERSION,train=a.train,val=a.val,seed=a.seed,batch=a.batch,samples_per_epoch=a.samples_per_epoch,
              train_frames=len(train),val_frames=len(val),train_positive=int(positive.sum()),threshold=.5,
              manifests={x:hashlib.sha256((Path(x)/"manifest.json").read_bytes()).hexdigest() for x in a.train+a.val})
    print(meta,flush=True)
    for epoch in range(a.epochs):
        model.train();losses=[]
        for rgb,depth,mask in train_loader:
            x=rgbd_tensor(rgb.to(device),depth.to(device));y=mask.to(device).float().unsqueeze(1)
            # Mild RGB brightness and axial-depth jitter; no alteration of masks.
            x[:,:3]=(x[:,:3]*torch.empty((len(x),1,1,1),device=device).uniform_(.8,1.2)).clamp(0,1)
            x[:,3:]=(x[:,3:]+torch.randn_like(x[:,3:])*.002).clamp(0,1)
            loss=segmentation_loss(model(x),y)
            optimizer.zero_grad();loss.backward();optimizer.step();losses.append(float(loss.detach()))
        model.eval();tp=fp=fn=0
        with torch.inference_mode():
            for rgb,depth,mask in val_loader:
                pred=model(rgbd_tensor(rgb.to(device),depth.to(device))).sigmoid()[:,0]>=.5
                gt=mask.to(device).bool()
                tp+=int((gt&pred).sum());fp+=int((~gt&pred).sum());fn+=int((gt&~pred).sum())
        row=dict(epoch=epoch+1,train_loss=float(np.mean(losses)),val_iou=tp/max(1,tp+fp+fn),
                 val_pixel_precision=tp/max(1,tp+fp),val_pixel_recall=tp/max(1,tp+fn))
        history.append(row);print(row,flush=True)
        if row["val_iou"]>best:
            best=row["val_iou"];tmp=out.with_suffix(".tmp");torch.save(dict(version=VERSION,model=model.state_dict(),threshold=.5,metadata=meta),tmp);tmp.replace(out)
        out.with_suffix(".metrics.json").write_text(json.dumps(dict(metadata=meta,history=history),indent=2))
if __name__=="__main__":main()
