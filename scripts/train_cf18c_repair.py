"""Matched fixed-budget repair training; no validation checkpoint tuning."""
import argparse,json
from pathlib import Path
import numpy as np
from scripts.evaluate_cf18_flow_candidates import sha256

def main():
    import h5py,torch
    from torch.utils.data import Dataset,DataLoader
    from warehouse_nav.counterfactual.repair_model import METHODS,RepairNet,loss_for
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--epochs',type=int,default=12);p.add_argument('--batch',type=int,default=4)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='cuda:0')
    a=p.parse_args()
    if min(a.epochs,a.batch)<1:p.error('Positive epochs/batch')
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=False)
    class Data(Dataset):
        def __init__(self,path):
            self.path=path
            with h5py.File(path,'r') as f:
                if f.attrs['schema']!='cf-repair-v1' or not f.attrs['complete']:raise ValueError('Incomplete repair dataset')
                self.keys=sorted(f.keys());self.flow_sha=str(f.attrs['flow_sha256'])
                self.plan_sha=str(f.attrs['phase17c_plan_sha256'])
                if len(self.keys)!=int(f.attrs['fixtures']):raise ValueError('Fixture count mismatch')
        def __len__(self):return len(self.keys)
        def __getitem__(self,i):
            with h5py.File(self.path,'r') as f:
                g=f[self.keys[i]]
                return tuple(torch.from_numpy(g[k][...]) for k in ('rgb','depth','state','source','target','valid','source_risk','source_certain'))
    ds=Data(a.data)
    meta=dict(seed=a.seed,epochs=a.epochs,batch=a.batch,lr=3e-4,paired_weight=1.,
              data_sha256=sha256(a.data),flow_sha256=ds.flow_sha,phase17c_plan_sha256=ds.plan_sha,fixtures=len(ds),
              checkpoint_selection='fixed final epoch',methods=list(METHODS))
    (out/'plan.json').write_text(json.dumps(meta,indent=2))
    torch.manual_seed(a.seed);initial={k:v.clone() for k,v in RepairNet().state_dict().items()}
    for method in METHODS:
        torch.manual_seed(a.seed)
        m=RepairNet().to(a.device);m.load_state_dict(initial)
        opt=torch.optim.AdamW(m.parameters(),lr=3e-4)
        dl=DataLoader(ds,batch_size=a.batch,shuffle=True,generator=torch.Generator().manual_seed(a.seed))
        rng=torch.Generator().manual_seed(a.seed+18100);history=[]
        for epoch in range(a.epochs):
            m.train();values=[]
            for b in dl:
                b=[x.to(a.device) for x in b];n=len(b[0])
                t=torch.rand(n,generator=rng);t=torch.where(torch.rand(n,generator=rng)<.25,torch.zeros_like(t),t).to(a.device)
                loss,base,pair=loss_for(m,b,method,t)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
                values.append([float(loss.detach()),float(base),float(pair)])
            v=np.mean(values,0).tolist();row=dict(epoch=epoch+1,loss=v[0],base=v[1],paired_diagnostic=v[2])
            history.append(row);print(method,row,flush=True)
            (out/f'{method}.json').write_text(json.dumps(history,indent=2))
        torch.save(dict(model=m.state_dict(),metadata=meta,method=method,epoch=a.epochs),out/f'{method}.pt')
    print(f'Saved {out}')
if __name__=='__main__':main()
