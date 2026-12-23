"""Read-only audit of local V3 data + existing Phase15 results. No Isaac launch."""
import argparse,hashlib,json
from pathlib import Path
import h5py
from warehouse_nav.data.windows import episode_split,window_pool

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data/expert_diverse_v3_full.h5')
    p.add_argument('--root',default='runs/phase15_final');p.add_argument('--output',required=True);a=p.parse_args()
    out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    print('Hashing original dataset (read-only)...',flush=True)
    data_hash=sha(a.data)
    with h5py.File(a.data,'r') as f:
        if f.attrs.get('schema')!='warehouse-v3' or any(k.startswith('pending_') for k in f):raise ValueError('Wrong/incomplete V3 data')
        tr,va=episode_split(f,42);keys=[k for k in f if k.startswith('episode_')]
        dataset=dict(sha256=data_hash,episodes=len(keys),frames=sum(len(f[k]['action']) for k in keys),
            outcomes={s:sum(f[k].attrs['outcome']==s for k in keys) for s in sorted({f[k].attrs['outcome'] for k in keys})},
            train_episodes=len(tr),val_episodes=len(va),train_windows=sum(len(window_pool(f[k],10)[0]) for k in tr),
            val_windows=sum(len(window_pool(f[k],10)[0]) for k in va),train_keys=tr,val_keys=va)
    roots=Path(a.root);groups=['architecture','architecture-shift','temporal','ppo-curve','ppo-shift','clutter','traffic','traffic-shift']
    rows=[];failures=[]
    for group in groups:
        folder=roots/group;done=json.loads((folder/'complete.json').read_text());plan=json.loads((folder/'plan.json').read_text())
        if plan.get('smoke') or plan.get('group')!=group:failures.append(f'{group}: wrong plan')
        if sha(folder/'plan.json')!=done['plan_sha256'] or sha(folder/'summary.json')!=done['summary_sha256']:
            failures.append(f'{group}: modified plan/summary')
        if set(done['reports'])!={j['id'] for j in plan['jobs']}:failures.append(f'{group}: report coverage')
        n=0
        for name,digest in done['reports'].items():
            path=folder/(name+'.json')
            if not path.is_file() or sha(path)!=digest:failures.append(f'{group}/{name}: missing or altered');continue
            report=json.loads(path.read_text()); ep=report.get('episodes')
            if not isinstance(ep,list):failures.append(f'{group}/{name}: no episode list')
            else:n+=len(ep)
        for name,digest in done['derived'].items():
            path=folder/name
            if not path.is_file() or sha(path)!=digest:failures.append(f'{group}/{name}: missing or altered derived report')
        rows.append(dict(group=group,reports=len(done['reports']),executions=n))
        print(rows[-1],flush=True)
    match=all(dataset[k]==v for k,v in dict(train_episodes=76,val_episodes=19,train_windows=25439,val_windows=6195).items())
    if not match:failures.append('Actual dataset counts differ from archived manuscript metadata')
    if sum(x['reports'] for x in rows)!=102 or sum(x['executions'] for x in rows)!=2088:failures.append('Report/execution count differs from manuscript')
    report=dict(dataset=dataset,suites=rows,failures=failures,pass_audit=not failures)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!='dataset'},indent=2),flush=True)
    if failures:raise SystemExit(2)
if __name__=='__main__':main()
