"""Same-data/same-architecture 4-arm development experiment.

All arms use combined original+mirrored train data. Select checkpoints only
by hard-ID development Brier. Original val and combined-shift val are not
checkpoint objectives. Shift set evaluated only after checkpoint selection.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import h5py
import torch
from torch.utils.data import DataLoader,ConcatDataset
from scripts.train_counterfactual_risk import Pairs
from scripts.evaluate_cf17_diagnostics import summarize,order_metrics
from warehouse_nav.counterfactual.risk import RiskNet
from warehouse_nav.counterfactual.interaction import METHODS,objective

def logits_for(model,b):
    rgb,depth,state,actions=b[:4];n=rgb.shape[0]
    return model(rgb.flatten(0,1),depth.flatten(0,1),
                 state[:,None].expand(-1,3,-1).reshape(n*3,4),
                 actions[:,None].expand(-1,3,-1,-1,-1).reshape(n*3,*actions.shape[1:])).reshape(n,3,-1)

def interaction_metrics(logit,risk,certain):
    r=risk.astype(bool); c=certain.astype(bool).all(1)&(~r[:,0])
    pos=c&r[:,1]&(~r[:,2]);neg=c&(~r[:,1])&r[:,2]
    dd=(logit[:,1]-logit[:,2]);all_gaps=[];macro=[]
    for i in range(len(dd)):
        gaps=(dd[i,pos[i]][:,None]-dd[i,neg[i]][None,:]).ravel()
        if len(gaps):
            all_gaps.extend(gaps);macro.append(order_metrics(gaps)['accuracy'])
    result=order_metrics(all_gaps)
    result.update(fixture_count=len(macro),fixture_macro_accuracy=float(np.mean(macro)) if macro else None)
    return result

@torch.inference_mode()
def evaluate(model,loader,device):
    model.eval();ls=[];rs=[];cs=[];ps=[]
    for b in loader:
        b=[x.to(device) for x in b];ls.append(logits_for(model,b).cpu())
        rs.append(b[4].cpu());cs.append(b[5].cpu());ps.append(b[6].cpu())
    l=torch.cat(ls);r=torch.cat(rs).numpy();c=torch.cat(cs).numpy();p=torch.cat(ps).numpy()
    if not torch.isfinite(l).all():raise RuntimeError('Nonfinite logits')
    result=summarize(l.sigmoid().numpy(),r,c,p)
    result['interaction_logit_order']=interaction_metrics(l.numpy(),r,c)
    return result

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def seed_range(ds,lo,hi):
    if not ds.seeds or not all(lo<=s<hi for s in ds.seeds):
        raise ValueError(f'Invalid seed split: {ds.path}; expected [{lo},{hi})')

def count_bidirectional(ds):
    with h5py.File(ds.path,'r') as f:
        total=0
        for key in ds.keys:
            r=f[key]['risk'][...].astype(bool);c=f[key]['certain'][...].astype(bool).all(0)&(~r[0])
            total+=int((c&r[1]&(~r[2])).any() and (c&(~r[1])&r[2]).any())
        return total

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--train-original',required=True);ap.add_argument('--train-hard',required=True)
    ap.add_argument('--val-original',required=True);ap.add_argument('--val-hard',required=True)
    ap.add_argument('--eval-shift')
    ap.add_argument('--epochs',type=int,default=12);ap.add_argument('--batch',type=int,default=4)
    ap.add_argument('--seed',type=int,default=42);ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--rank-weight',type=float,default=1.);ap.add_argument('--extra-weight',type=float,default=1.)
    ap.add_argument('--output-dir',required=True)
    a=ap.parse_args()
    if min(a.epochs,a.batch)<1 or min(a.rank_weight,a.extra_weight)<0:ap.error('Invalid hyperparameters')
    specs=[('train_original',a.train_original,'train',71100,71500),
           ('train_hard',a.train_hard,'train',71500,72300),
           ('val_original',a.val_original,'val',73000,73400),
           ('val_hard',a.val_hard,'val',73410,73500)]
    if a.eval_shift:specs.append(('eval_shift',a.eval_shift,'val',73500,74000))
    datasets={};seen=set();data_meta={}
    for name,path,role,lo,hi in specs:
        ds=Pairs(path,role);seed_range(ds,lo,hi)
        if ds.seeds&seen:raise ValueError('Seed overlap across splits')
        seen|=ds.seeds;datasets[name]=ds;data_meta[name]=dict(sha256=sha(path),plan=ds.plan,n=len(ds),seeds=sorted(ds.seeds))
    bidir_counts={k:count_bidirectional(ds) for k,ds in datasets.items()}
    for name in ('train_hard','val_hard','eval_shift'):
        if name in datasets and bidir_counts[name]!=len(datasets[name]):
            raise ValueError(f'{name} does not contain bidirectional switches in every fixture')
    expected_bidir=bidir_counts['train_original']+bidir_counts['train_hard']
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=False)
    meta=dict(seed=a.seed,epochs=a.epochs,batch=a.batch,rank_weight=a.rank_weight,extra_weight=a.extra_weight,
              datasets=data_meta,bidirectional_counts=bidir_counts,selection='minimum hard-ID development Brier',
              methods=list(METHODS),model='RiskNet',lr=3e-4)
    def savejson(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False))
    savejson(out/'plan.json',meta)
    train_dataset=ConcatDataset([datasets['train_original'],datasets['train_hard']])
    val={k:DataLoader(datasets[k],batch_size=a.batch) for k in datasets if k.startswith('val_') or k=='eval_shift'}
    # Deterministic seeded initialization and shuffled batches across all methods.
    torch.manual_seed(a.seed)
    initial={k:v.clone() for k,v in RiskNet().state_dict().items()}
    for name in METHODS:
        torch.manual_seed(a.seed)
        model=RiskNet().to(a.device);model.load_state_dict(initial)
        opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
        train=DataLoader(train_dataset,batch_size=a.batch,shuffle=True,generator=torch.Generator().manual_seed(a.seed))
        best=float('inf');history=[]
        for epoch in range(a.epochs):
            model.train();losses=[];bidirectional=0
            for b in train:
                b=[x.to(a.device) for x in b];log=logits_for(model,b)
                loss,terms=objective(log,b[4],b[5],name,a.rank_weight,a.extra_weight)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                losses.append(float(loss.detach()));bidirectional+=int(terms['bidirectional_fixtures'].item())
            if bidirectional!=expected_bidir:
                raise ValueError(f'Expected {expected_bidir} bidirectional train fixtures, found {bidirectional}')
            metrics={k:evaluate(model,loader,a.device) for k,loader in val.items() if k!='eval_shift'}
            if not metrics['val_hard']['interaction_logit_order']['fixture_count']==len(datasets['val_hard']):
                raise ValueError('Hard validation fixtures lack bidirectional label switches')
            row=dict(epoch=epoch+1,loss=float(np.mean(losses)),metrics=metrics)
            history.append(row);savejson(out/f'{name}.json',history)
            hard=metrics['val_hard'];print(name,epoch+1,'brier',hard['pooled']['brier'],
                'mirror',hard['mirror_all']['accuracy'],'interaction',hard['interaction_logit_order']['accuracy'],flush=True)
            if hard['pooled']['brier']<best:
                best=hard['pooled']['brier'];torch.save(dict(model=model.state_dict(),metadata=meta,method=name,epoch=epoch+1,metrics=metrics),out/f'{name}.pt')
    summary=dict(metadata=meta,methods={})
    for name in METHODS:
        checkpoint=torch.load(out/f'{name}.pt',map_location='cpu',weights_only=True)
        model=RiskNet().to(a.device);model.load_state_dict(checkpoint['model'])
        metrics={k:evaluate(model,loader,a.device) for k,loader in val.items()}
        summary['methods'][name]=dict(epoch=checkpoint['epoch'],metrics=metrics)
    savejson(out/'summary.json',summary);print(f'Saved {out}/summary.json',flush=True)
if __name__=='__main__':main()
