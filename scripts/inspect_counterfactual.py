"""Audit rendered pairs without launching Isaac."""
import argparse,json,h5py,numpy as np
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);a=p.parse_args()
    with h5py.File(a.data,'r') as f:
        if f.attrs['schema']!='cf-render-v1':raise ValueError('Wrong schema')
        keys=sorted(k for k in f if k.startswith('pair_'))
        seen=set();switches=labels=hazards=0;same_action_flips=0
        for k in keys:
            g=f[k];seed=int(g.attrs['seed'])
            if seed in seen:raise ValueError('Duplicate seed')
            seen.add(seed);r=g['risk'][:];c=g['certain'][:].astype(bool);best=g['best'][:]
            if g['rgb'].shape!=(3,224,224,3) or g['depth'].shape!=(3,224,224,1) or g['actions'].shape!=(16,10,2) or r.shape!=(3,16):
                raise ValueError(f'Wrong shapes: {k}')
            if not np.isfinite(g['depth'][:]).all() or not np.all(np.asarray(g.attrs['visible_pixels'])>=30):
                raise ValueError(f'Bad depth: {k}')
            if not np.array_equal(r[:,best[0]],[0,1,0]) or not c[:,best[0]].all():raise ValueError(f'Bad nominal intervention: {k}')
            same_action_flips+=1;switches+=int(((r[1:]!=r[:1])&c[1:]&c[:1]).sum())
            labels+=int(c.sum());hazards+=int(r[c].sum())
        report=dict(role=str(f.attrs['role']),requested=int(f.attrs['requested']),accepted=len(keys),
            rejected=int(f.attrs['rejected']),complete=bool(f.attrs['complete']),certain_labels=labels,
            hazardous_labels=hazards,switch_pairs=switches,verified_nominal_flips=same_action_flips,
            plan_sha256=str(f.attrs['plan_sha256']))
        print(json.dumps(report,indent=2))
        if not report['complete'] or len(keys)<.8*report['requested'] or labels==hazards or not hazards or not switches:
            raise RuntimeError('Dataset failed pilot gate')
if __name__=='__main__':main()
