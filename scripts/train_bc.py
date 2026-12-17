"""Train the existing BC policy with uniform or diversity-prioritized action chunks."""
import argparse,json
from pathlib import Path
import torch
from torch.utils.data import DataLoader,RandomSampler,ConcatDataset,WeightedRandomSampler
from warehouse_nav.data.sequences import Sequences
from warehouse_nav.data.diversity_sampler import build_sampler,sampling_probabilities
from warehouse_nav.models.policy import Policy

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="data/expert_pilot.h5")
    p.add_argument("--backbone",choices=["cnn","dinov2","state"],default="cnn")
    p.add_argument("--head",choices=["deterministic","cvae","flow"],default="deterministic")
    p.add_argument("--horizon",type=int);p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--batch",type=int,default=8);p.add_argument("--output",default="runs/bc.pt")
    p.add_argument("--seed",type=int,default=42);p.add_argument("--split-seed",type=int,default=42)
    p.add_argument("--sampling",choices=["uniform","prioritized"],default="uniform")
    p.add_argument("--collection-config");p.add_argument("--rho",type=float);p.add_argument("--exponent",type=float)
    p.add_argument("--samples-per-epoch",type=int);p.add_argument("--include-failed",action="store_true")
    p.add_argument("--extra-expert-data",action="append",default=[],help="Additional expert HDF5, train-only; repeat for multiple files")
    p.add_argument("--dagger-data",action="append",default=[],help="Additional train-only DAgger files; repeat for multiple rounds")
    p.add_argument("--dagger-fraction",type=float,default=.3)
    p.add_argument("--init-checkpoint",help="Initialize model weights, with a fresh optimizer")
    p.add_argument("--history",type=int,default=1);p.add_argument("--history-stride",type=int,default=1)
    p.add_argument("--history-mode",choices=["past","repeat"],default="past")
    p.add_argument("--device",default=None,help="Training device; default auto")
    p.add_argument("--val-samples",type=int,default=None,help="Fixed validation subset (without replacement)")
    a=p.parse_args()
    sampling={}
    if a.collection_config:
        from warehouse_nav.data.v3_config import read_config
        sampling=read_config(a.collection_config)["sampling"]
    horizon=a.horizon if a.horizon is not None else sampling.get("action_horizon",10)
    rho=a.rho if a.rho is not None else sampling.get("prioritized_fraction",.7)
    exponent=a.exponent if a.exponent is not None else sampling.get("exponent",1.)
    if min(horizon,a.epochs,a.batch)<1 or (a.samples_per_epoch is not None and a.samples_per_epoch<1):
        p.error("horizon, epochs, batch and sample budget must be positive")
    if a.dagger_data and a.extra_expert_data:p.error("Train extra expert and DAgger sources separately in this version")
    if a.dagger_data and (horizon!=1 or not 0<a.dagger_fraction<1):p.error("DAgger requires horizon=1 and fraction in (0,1)")
    if not 0<=rho<=1 or exponent<0:p.error("Invalid sampling parameters")
    if a.val_samples is not None and a.val_samples<1:p.error("Positive validation budget required")
    if min(a.history,a.history_stride)<1:p.error("Positive history and stride required")
    if a.history>1 and a.dagger_data:p.error("Temporal DAgger is not implemented")
    if a.history==1 and a.history_mode!="past":p.error("Repeat control requires history > 1")
    torch.manual_seed(a.seed);device=a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if torch.device(device).type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA requested but unavailable")
    cfg=dict(backbone=a.backbone,head=a.head,horizon=horizon)
    if a.history>1:cfg.update(history=a.history,history_stride=a.history_stride)
    temporal_args=dict(history=a.history,history_stride=a.history_stride,history_mode=a.history_mode)
    train_data=Sequences(a.data,"train",horizon,a.split_seed,a.include_failed,a.extra_expert_data,**temporal_args)
    val_data=Sequences(a.data,"val",horizon,a.split_seed,**temporal_args)
    n=a.samples_per_epoch or len(train_data)
    training_set=train_data;dagger_meta={}
    if a.dagger_data:
        from warehouse_nav.data.dagger_dataset import DaggerSequences,mixed_probabilities
        extra=DaggerSequences(a.dagger_data,a.data)
        training_set=ConcatDataset([train_data,extra])
        probs=mixed_probabilities(train_data.window_scores,extra.window_scores,a.dagger_fraction,rho if a.sampling=="prioritized" else 0.,exponent)
        sampler=WeightedRandomSampler(torch.as_tensor(probs,dtype=torch.double),n,replacement=True,generator=torch.Generator().manual_seed(a.seed))
        ess=float(1/(probs**2).sum())
        dagger_meta=dict(dagger_paths=a.dagger_data,dagger_fraction=a.dagger_fraction,dagger_windows=len(extra),dagger_episodes=extra.episode_keys)
    elif a.sampling=="prioritized":
        sampler=build_sampler(train_data.window_scores,rho,n,a.seed,exponent)
        probs=sampling_probabilities(train_data.window_scores,rho,exponent)
        ess=float(1/(probs**2).sum())
    elif a.samples_per_epoch is not None:
        sampler=RandomSampler(train_data,replacement=True,num_samples=n,generator=torch.Generator().manual_seed(a.seed))
        ess=float(len(train_data))
    else:
        sampler=RandomSampler(train_data,generator=torch.Generator().manual_seed(a.seed))
        ess=float(len(train_data))
    train=DataLoader(training_set,batch_size=a.batch,sampler=sampler)
    if a.val_samples is not None and a.val_samples<len(val_data):
        indices=torch.randperm(len(val_data),generator=torch.Generator().manual_seed(a.split_seed))[:a.val_samples].sort().values.tolist()
        val=DataLoader(torch.utils.data.Subset(val_data,indices),batch_size=a.batch)
    else:val=DataLoader(val_data,batch_size=a.batch)
    metadata=dict(data=a.data,sampling=a.sampling,rho=rho,exponent=exponent,seed=a.seed,split_seed=a.split_seed,
                  include_failed=a.include_failed,train_episodes=train_data.episode_keys,val_episodes=val_data.episode_keys,
                  train_windows=len(train_data),val_windows=len(val_data),samples_per_epoch=n,effective_sample_size=ess)
    metadata.update(dagger_meta,init_checkpoint=a.init_checkpoint,extra_expert_data=a.extra_expert_data,**temporal_args,device=str(device),validation_samples=len(val.dataset))
    print(json.dumps(metadata,indent=2),flush=True)
    m=Policy(**cfg).to(device)
    if a.init_checkpoint:
        ck=torch.load(a.init_checkpoint,map_location=device,weights_only=True)
        if ck["config"]!=cfg:raise ValueError("Initial checkpoint architecture differs from requested model")
        m.load_state_dict(ck["model"])
    opt=torch.optim.AdamW(filter(lambda p:p.requires_grad,m.parameters()),lr=3e-4)
    best=float("inf");out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);history=[]
    for epoch in range(a.epochs):
        m.train();total=0;count=0
        for batch_idx,batch in enumerate(train):
            loss=m.loss(*(x.to(device) for x in batch));opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
            total+=loss.item()*len(batch[0]);count+=len(batch[0])
            if (batch_idx+1)%100==0:print(f"Epoch {epoch+1}/{a.epochs} train {batch_idx+1}/{len(train)} loss={total/count:.5f}",flush=True)
        m.eval();err=0;size=0
        print(f"Epoch {epoch+1}/{a.epochs} validating {len(val.dataset)} windows",flush=True)
        # Fixed validation randomness across epochs (generative heads).
        with torch.random.fork_rng(devices=[torch.device(device).index if torch.device(device).index is not None else torch.cuda.current_device()] if torch.device(device).type=="cuda" else []),torch.no_grad():
            torch.manual_seed(a.split_seed)
            for batch_idx,(rgb,dep,state,act) in enumerate(val):
                pred=m.sample(rgb.to(device),dep.to(device),state.to(device))
                err+=(pred-act.to(device)).square().sum().item();size+=act.numel()
                if (batch_idx+1)%100==0:print(f"Validation {batch_idx+1}/{len(val)}",flush=True)
        result=dict(epoch=epoch+1,train_loss=total/count,val_mse=err/size)
        history.append(result);print(json.dumps(result),flush=True)
        if err/size<best:
            best=err/size
            torch.save(dict(config=cfg,model=m.state_dict(),val_mse=best,training=metadata),out)
        out.with_suffix(".metrics.json").write_text(json.dumps(dict(metadata=metadata,history=history),indent=2))
if __name__=="__main__":main()
