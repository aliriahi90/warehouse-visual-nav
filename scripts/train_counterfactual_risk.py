"""Matched BCE vs BCE+CF ranking pilot. Test split never used for checkpoint selection."""
import argparse,hashlib,json
from pathlib import Path
import h5py,numpy as np,torch
from torch.utils.data import Dataset,DataLoader
from warehouse_nav.counterfactual.risk import RiskNet,objective

class Pairs(Dataset):
    def __init__(self,path,role):
        self.path=str(path)
        with h5py.File(path,'r') as f:
            if f.attrs['schema']!='cf-render-v1' or f.attrs['role']!=role or not f.attrs['complete']:
                raise ValueError(f'Wrong/incomplete dataset: {path}')
            self.keys=sorted(k for k in f if k.startswith('pair_'))
            self.seeds={int(f[k].attrs['seed']) for k in self.keys}
            if len(self.keys)<.8*int(f.attrs['requested']) or len(self.keys)!=len(self.seeds):
                raise ValueError('Too few verified views or duplicate seeds')
            self.plan=str(f.attrs['plan_sha256'])
    def __len__(self):return len(self.keys)
    def __getitem__(self,i):
        with h5py.File(self.path,'r') as f:
            g=f[self.keys[i]]
            return tuple(torch.from_numpy(g[k][...]) for k in ('rgb','depth','state','actions','risk','certain','progress','best'))

def logits_for(model, b):
    rgb, depth, state, actions, *_ = b
    n = rgb.shape[0]

    return model(
        rgb.flatten(0, 1),
        depth.flatten(0, 1),
        state[:, None].expand(-1, 3, -1).reshape(n * 3, 4),
        actions[:, None]
        .expand(-1, 3, -1, -1, -1)
        .reshape(n * 3, *actions.shape[1:])
    ).reshape(n, 3, -1)

@torch.no_grad()
def evaluate(model,loader,device):
    model.eval(); preds=[];targets=[];n_rank=n_correct=0;danger=all_chosen=0;progress=0.;uncertain_selected=0
    for b in loader:
        b=[x.to(device) for x in b];r,c,p=b[4:7]; log=logits_for(model,b);pr=log.sigmoid()
        mask=c.bool();preds.extend(pr[mask].cpu().tolist());targets.extend(r[mask].cpu().tolist())
        diff=r[:,1:].float()-r[:,:1].float();sw=(diff.abs()>.5)&mask[:,1:]&mask[:,:1]
        n_rank+=sw.sum().item();n_correct+=(((log[:,1:]-log[:,:1])*diff>0)&sw).sum().item()
        # Risk score plus scene-independent kinematic goal progress; risk labels used only AFTER selection.
        j=(p-2*pr).argmax(-1,keepdim=True)  # p is geometry-independent kinematic progress; this is not a real rollout
        chosen=r.gather(-1,j);danger+=chosen.sum().item();all_chosen+=chosen.numel()
        progress+=p.gather(-1,j).sum().item();uncertain_selected+=(1-c.gather(-1,j)).sum().item()
    y=np.asarray(targets);q=np.asarray(preds)
    if not len(y) or not n_rank or not (y==1).any() or not (y==0).any():raise ValueError('Degenerate evaluation labels')
    # Stable, tie-aware AUROC and stepwise average precision without extra dependencies.
    order=np.argsort(-q,kind='stable');ys=y[order];qs=q[order]
    ends=np.r_[np.flatnonzero(np.diff(qs)!=0),len(qs)-1]
    tp=np.r_[0,np.cumsum(ys)[ends]];fp=np.r_[0,(ends+1)-np.cumsum(ys)[ends]]
    tpr=tp/tp[-1];fpr=fp/fp[-1]
    auc=float(np.sum(np.diff(fpr)*(tpr[:-1]+tpr[1:])/2))
    ap=float(np.sum(np.diff(tpr)*tp[1:]/(tp[1:]+fp[1:])))
    return dict(label_count=len(y),brier=float(np.mean((q-y)**2)),auroc=auc,
        average_precision=ap,risk_switch_pairs=n_rank,ranking_accuracy=n_correct/n_rank,
        threshold_false_negative=float(((q<.5)&(y==1)).sum()/(y==1).sum()),
        analytic_selection_risk=danger/all_chosen,analytic_selection_progress=progress/all_chosen,analytic_selection_uncertain=uncertain_selected/all_chosen)

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--train',required=True);p.add_argument('--val',required=True)
    p.add_argument('--epochs',type=int,default=10);p.add_argument('--batch',type=int,default=4);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--rank-weight',type=float,default=1.);p.add_argument('--device',default='cuda:0')
    p.add_argument('--output-dir',required=True);a=p.parse_args()
    if min(a.epochs,a.batch)<1 or a.rank_weight<0:p.error('Invalid hyperparameters')
    tr,va=Pairs(a.train,'train'),Pairs(a.val,'val')
    if tr.seeds&va.seeds:raise ValueError('Train/validation seed overlap')
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=False)
    meta=dict(seed=a.seed,epochs=a.epochs,batch=a.batch,rank_weight=a.rank_weight,
        train_sha256=sha(a.train),val_sha256=sha(a.val),train_pairs=len(tr),val_pairs=len(va),
        train_plan=tr.plan,val_plan=va.plan,selection='min validation Brier')
    (out/'plan.json').write_text(json.dumps(meta,indent=2))
    for name,w in [('bce',0.),('counterfactual',a.rank_weight)]:
        torch.manual_seed(a.seed)
        model=RiskNet().to(a.device);opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
        train=DataLoader(tr,batch_size=a.batch,shuffle=True,generator=torch.Generator().manual_seed(a.seed))
        val=DataLoader(va,batch_size=a.batch);best=float('inf');history=[]
        for epoch in range(a.epochs):
            model.train();losses=[]
            for b in train:
                b=[x.to(a.device) for x in b];log=logits_for(model,b)
                loss,_=objective(log,b[4],b[5],w);opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss))
            metrics=evaluate(model,val,a.device);row=dict(epoch=epoch+1,loss=float(np.mean(losses)),**metrics)
            history.append(row);print(name,row,flush=True)
            if metrics['brier']<best:
                best=metrics['brier'];torch.save(dict(model=model.state_dict(),metadata=meta,method=name,metrics=metrics),out/f'{name}.pt')
            (out/f'{name}.json').write_text(json.dumps(history,indent=2))
    print('Finished matched pilot; do not tune on test.',flush=True)
if __name__=='__main__':main()
