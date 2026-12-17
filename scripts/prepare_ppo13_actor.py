"""Extract frozen RGB-D context once, then fit matched PPO initial actors."""
import argparse
from pathlib import Path
import os
import numpy as np
from warehouse_nav.rl.ppo13_common import VERSION,sha256,stats_for_train,normalize_features,atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoder",required=True);p.add_argument("--data",default="data/expert_diverse_v3_full.h5")
    p.add_argument("--output-dir",required=True);p.add_argument("--device",default="cuda:0")
    p.add_argument("--split-seed",type=int,default=42);p.add_argument("--train-seeds",type=int,nargs="+",default=[42])
    p.add_argument("--train-windows",type=int,default=5000);p.add_argument("--val-windows",type=int,default=1000)
    p.add_argument("--encode-batch",type=int,default=4);p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--batch",type=int,default=128);p.add_argument("--lr",type=float,default=.001)
    a=p.parse_args()
    if min(a.train_windows,a.val_windows,a.encode_batch,a.epochs,a.batch)<1 or a.lr<=0 or len(set(a.train_seeds))!=len(a.train_seeds):
        p.error("Invalid budget")
    import torch
    from torch.utils.data import DataLoader,Subset
    from warehouse_nav.data.sequences import Sequences
    from warehouse_nav.rl.ppo13 import FrozenContext,Actor,actor_state
    out=Path(a.output_dir)
    if out.exists():raise FileExistsError("Choose a fresh actor-init directory")
    encoder=FrozenContext(a.encoder,a.device)
    split=encoder.training.get("split_seed")
    if split is not None and split!=a.split_seed:raise ValueError("Use the encoder's original split seed")
    if encoder.training.get("extra_expert_data") or encoder.training.get("dagger_paths") or encoder.training.get("include_failed"):
        raise ValueError("This matched study requires the original V3-only successful-episode encoder")
    args=dict(history=encoder.model.history,history_stride=encoder.model.history_stride,history_mode=encoder.history_mode)
    datasets={name:Sequences(a.data,name,1,a.split_seed,**args) for name in ("train","val")}
    for name,ds in datasets.items():
        stored=encoder.training.get(name+"_episodes")
        if stored is None:raise ValueError("Encoder must have original episode split metadata (use Phase 11 or 12 checkpoint)")
        if set(stored)!=set(ds.episode_keys):raise ValueError(f"Encoder and requested demonstration {name} split differ")
    out.mkdir(parents=True)
    meta=dict(version=VERSION,encoder=str(a.encoder),encoder_sha256=encoder.sha,encoder_config=encoder.config,
        data=str(a.data),data_sha256=sha256(a.data),split_seed=a.split_seed,feature_dim=encoder.dim,**args,
        train_episodes=datasets["train"].episode_keys,val_episodes=datasets["val"].episode_keys,
        train_seeds=a.train_seeds,epochs=a.epochs,batch=a.batch,lr=a.lr)
    atomic_json(out/"preparation_plan.json",meta)
    features={};targets={}
    selection={}
    for name,ds in datasets.items():
        n=min(len(ds),a.train_windows if name=="train" else a.val_windows)
        ix=np.sort(np.random.default_rng(a.split_seed+(0 if name=="train" else 1)).choice(len(ds),n,replace=False))
        selection[name]=[list(ds.index[i]) for i in ix]
        zs=[];ys=[]
        for i,(rgb,dep,state,action) in enumerate(DataLoader(Subset(ds,ix.tolist()),batch_size=a.encode_batch)):
            zs.append(encoder.encode(rgb,dep,state));ys.append(action[:,0].float().numpy())
            if i%100==0:print(f"Encoding {name}: {min((i+1)*a.encode_batch,n)}/{n}",flush=True)
        features[name]=np.concatenate(zs);targets[name]=np.concatenate(ys)
        if not np.isfinite(targets[name]).all() or np.abs(targets[name]).max()>1.0001:
            raise ValueError("Invalid normalized expert actions")
    atomic_json(out/"selected_windows.json",selection)
    mean,scale=stats_for_train(features["train"])
    x={k:torch.from_numpy(normalize_features(v,mean,scale)) for k,v in features.items()}
    y={k:torch.from_numpy(v.astype(np.float32)) for k,v in targets.items()}
    np.savez_compressed(out/"features.npz",train_x=x["train"].numpy(),train_y=y["train"].numpy(),
        val_x=x["val"].numpy(),val_y=y["val"].numpy(),mean=mean,scale=scale)
    meta.update(train_windows=len(x["train"]),val_windows=len(x["val"]),selected_windows_sha256=sha256(out/"selected_windows.json"))
    # Fresh independent actor starts per RL seed; no critic or PPO optimizer fit.
    for seed in a.train_seeds:
        torch.manual_seed(seed)
        net=Actor(encoder.dim);random=actor_state(net);optim=torch.optim.Adam(net.parameters(),lr=a.lr)
        gen=torch.Generator().manual_seed(seed)
        with torch.no_grad():initial=float((net(x["val"]).clamp(-1,1)-y["val"]).square().mean())
        best=float("inf");history=[];warm=None
        for epoch in range(a.epochs):
            net.train();losses=[]
            for ix in torch.randperm(len(x["train"]),generator=gen).split(a.batch):
                loss=(net(x["train"][ix])-y["train"][ix]).square().mean()
                optim.zero_grad();loss.backward();optim.step();losses.append(float(loss.detach())*len(ix))
            net.eval()
            with torch.no_grad():mse=float((net(x["val"]).clamp(-1,1)-y["val"]).square().mean())
            if not np.isfinite(mse):raise RuntimeError("Actor pretraining diverged")
            row=dict(epoch=epoch+1,train_mse=sum(losses)/len(x["train"]),val_mse=mse)
            history.append(row)
            if mse<best:best=mse;warm=actor_state(net)
            print(f"Actor seed={seed}: {row}",flush=True)
        m=dict(meta,seed=seed,initial_val_mse=initial,best_val_mse=best)
        path=out/f"actor_s{seed}.pt";tmp=path.with_suffix(".tmp")
        torch.save(dict(metadata=m,mean=torch.from_numpy(mean),scale=torch.from_numpy(scale),
            random_actor=random,warm_actor=warm),tmp)
        os.replace(tmp,path);atomic_json(path.with_suffix(".metrics.json"),dict(metadata=m,history=history))
    print(f"Actor bundles complete: {out}",flush=True)

if __name__=="__main__":main()
