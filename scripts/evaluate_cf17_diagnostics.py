"""Read-only developmental diagnostics for frozen Phase 17 checkpoints.

Never treats candidate labels or comparisons inside a fixture as independent
trials. The action-permuted and image-only scores are diagnostic perturbations
of a trained model, not independently trained baselines.
"""
import argparse, json
from pathlib import Path
import numpy as np

def binary_metrics(y,p):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float)
    if not len(y): return dict(n=0)
    pos=int(y.sum());neg=len(y)-pos
    out=dict(n=len(y),positive=pos,brier=float(np.mean((y-p)**2)))
    if pos:
        out['false_negative_rate']=float(np.mean(p[y==1]<.5))
    if pos and neg:
        order=np.argsort(-p,kind='stable'); ys=y[order]; ps=p[order]
        ends=np.r_[np.flatnonzero(np.diff(ps)!=0),len(ps)-1]
        tp=np.r_[0,np.cumsum(ys)[ends]];fp=np.r_[0,(ends+1)-np.cumsum(ys)[ends]]
        tpr=tp/pos;fpr=fp/neg
        out['auroc']=float(np.sum(np.diff(fpr)*(tpr[:-1]+tpr[1:])/2))
        out['average_precision']=float(np.sum(np.diff(tpr)*tp[1:]/(tp[1:]+fp[1:])))
    return out

def order_metrics(d):
    d=np.asarray(d,dtype=float)
    if not d.size:return dict(n=0,accuracy=None,mean_signed_gap=None)
    return dict(n=int(d.size),accuracy=float(np.mean((d>0)+.5*(d==0))),
                mean_signed_gap=float(np.mean(d)))

def summarize(prob,risk,certain,progress):
    m=certain.astype(bool); r=risk.astype(int); p=np.asarray(prob)
    result=dict(pooled=binary_metrics(r[m],p[m]))
    result['views']={}
    for i,name in enumerate(('nominal','intervention_a','intervention_b')):
        result['views'][name]=binary_metrics(r[:,i][m[:,i]],p[:,i][m[:,i]])
    within=[]; ratios=[]
    for i in range(p.shape[0]):
        ds=[]
        for j in range(3):
            pos=p[i,j][m[i,j]&(r[i,j]==1)];neg=p[i,j][m[i,j]&(r[i,j]==0)]
            if len(pos) and len(neg):ds.extend((pos[:,None]-neg[None,:]).ravel())
        within.extend(ds)
        if ds:ratios.append(order_metrics(ds)['accuracy'])
    result['within_view_order']=order_metrics(within)
    result['within_view_order']['fixture_macro_accuracy']=float(np.mean(ratios)) if ratios else None
    diff=r[:,1]-r[:,2]; valid=m[:,1]&m[:,2]&(diff!=0)
    result['mirror_a_riskier']=order_metrics((p[:,1]-p[:,2])[valid&(diff==1)])
    result['mirror_b_riskier']=order_metrics((p[:,2]-p[:,1])[valid&(diff==-1)])
    result['mirror_all']=order_metrics(((p[:,1]-p[:,2])*diff)[valid])
    d=r[:,1:]-r[:,:1];ok=m[:,1:]&m[:,:1]&(d!=0)
    result['nominal_switch_order']=order_metrics(((p[:,1:]-p[:,:1])*d)[ok])
    ids=np.argmax(progress-2*p,axis=2)[...,None]
    chosen=np.take_along_axis(r,ids,axis=2)
    reliable=np.take_along_axis(m,ids,axis=2)
    result['selection']=dict(analytic_risk=float(chosen.mean()),
        uncertain=float((~reliable).mean()),progress=float(np.take_along_axis(progress,ids,axis=2).mean()),
        n=int(chosen.size))
    return result

def main():
    import h5py,torch
    from warehouse_nav.counterfactual.risk import RiskNet
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',required=True);ap.add_argument('--checkpoint-dir',required=True)
    ap.add_argument('--output',required=True);ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--batch',type=int,default=4)
    ap.add_argument('--expect-mirrored',action='store_true')
    a=ap.parse_args()
    if a.batch<1:ap.error('batch must be positive')
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    ckpts={}
    for name in ('bce','counterfactual'):
        file=Path(a.checkpoint_dir)/f'{name}.pt'
        ckpts[name]=torch.load(file,map_location='cpu',weights_only=True)
        if ckpts[name]['method']!=name:raise ValueError(f'Wrong checkpoint {file}')
    if ckpts['bce']['metadata']!=ckpts['counterfactual']['metadata']:
        raise ValueError('Checkpoint metadata differ: expected matched experiment')
    with h5py.File(a.data,'r') as f:
        if f.attrs['schema']!='cf-render-v1' or f.attrs['role']!='val' or not f.attrs['complete']:
            raise ValueError('Expected complete development validation data')
        keys=sorted(k for k in f if k.startswith('pair_'))
        seeds=[int(f[k].attrs['seed']) for k in keys]
        if len(keys)<.8*int(f.attrs['requested']) or len(seeds)!=len(set(seeds)):
            raise ValueError('Visibility gate failed or duplicate seeds')
        if a.expect_mirrored and not all(73400<=s<74000 for s in seeds):
            raise ValueError('Expected reserved hard-development seeds')
        risk=np.stack([f[k]['risk'][...] for k in keys])
        certain=np.stack([f[k]['certain'][...] for k in keys])
        progress=np.stack([f[k]['progress'][...] for k in keys])
        if a.expect_mirrored:
            diff=risk[:,1].astype(int)-risk[:,2].astype(int)
            valid=certain[:,1].astype(bool)&certain[:,2].astype(bool)&certain[:,0].astype(bool)&(risk[:,0]==0)
            if not np.all((valid&(diff==1)).any(1)&(valid&(diff==-1)).any(1)):
                raise ValueError('Fixture lacks opposing reliable flips')
        # Same fixed random permutation of candidate identities for both methods;
        # shared across views within each matched fixture.
        permutations=np.stack([np.random.default_rng(s).permutation(risk.shape[-1]) for s in seeds])
        report=dict(dataset=str(a.data),plan_sha256=str(f.attrs['plan_sha256']),
                    requested=int(f.attrs['requested']),accepted=len(keys),seeds=seeds,
                    seed=int(ckpts['bce']['metadata']['seed']),mirrored=a.expect_mirrored,
                    methods={})
        for name in ckpts:
            model=RiskNet().to(a.device);model.load_state_dict(ckpts[name]['model']);model.eval()
            preds=[]
            with torch.inference_mode():
                for start in range(0,len(keys),a.batch):
                    batch=keys[start:start+a.batch]; n=len(batch)
                    rgb,depth,state,actions=[torch.from_numpy(np.stack([f[k][field][...] for k in batch])).to(a.device)
                        for field in ('rgb','depth','state','actions')]
                    obs_rgb=rgb.flatten(0,1);obs_depth=depth.flatten(0,1)
                    s=state[:,None].expand(-1,3,-1).reshape(n*3,4)
                    ac=actions[:,None].expand(-1,3,-1,-1,-1).reshape(n*3,*actions.shape[1:])
                    logits=model(obs_rgb,obs_depth,s,ac).reshape(n,3,-1)
                    preds.append(logits.sigmoid().cpu().numpy())
            p=np.concatenate(preds)
            if p.shape!=risk.shape or not np.isfinite(p).all():raise ValueError('Invalid predictions')
            perm=np.take_along_axis(p,np.broadcast_to(permutations[:,None,:],p.shape),axis=2)
            blind=np.broadcast_to(p.mean(axis=2,keepdims=True),p.shape)
            report['methods'][name]=dict(correct=summarize(p,risk,certain,progress),
                permuted_actions=summarize(perm,risk,certain,progress),
                image_constant_proxy=summarize(blind,risk,certain,progress),
                checkpoint_validation_metrics=ckpts[name]['metrics'])
            print(name,json.dumps(report['methods'][name]['correct'],indent=2),flush=True)
        with out.open('x',encoding='utf8') as fp:json.dump(report,fp,indent=2,allow_nan=False)
        print(f'Saved {out}')
if __name__=='__main__':main()
