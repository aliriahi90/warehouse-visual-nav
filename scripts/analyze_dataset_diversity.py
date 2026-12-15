"""Dataset coverage, quality and usable action-chunk counts; no camera loading."""
import argparse,json
from collections import Counter,defaultdict
import h5py
import numpy as np
from warehouse_nav.data.windows import window_pool,episode_split
from warehouse_nav.data.diversity_sampler import sampling_probabilities

def analyze(path,horizon=10,rho=.7,exponent=1.,split_seed=42):
    scenarios=defaultdict(Counter);outcomes=Counter();totals=Counter();rows=[];pool=[]
    with h5py.File(path,"r") as f:
        try:train,_=episode_split(f,split_seed)
        except ValueError:train=[]
        for key,g in sorted(f.items()):
            if not key.startswith("episode_"):continue
            outcome=str(g.attrs["outcome"]);scenario=str(g.attrs.get("scenario_type","legacy"))
            n=len(g["action"]);events=Counter(np.asarray(g["event_type"]).astype(str)) if "event_type" in g else Counter()
            v1,_=window_pool(g,1);vh,pri=window_pool(g,horizon)
            row=dict(episode=key,scenario=scenario,outcome=outcome,frames=n,eligible_one_step=len(v1),
                     eligible_horizon=len(vh),perturbed_frames=int(events["perturbation"]),
                     recovery_frames=int(events["recovery"]+events["replan_recovery"]),
                     recovery_attempts=int(g.attrs.get("recovery_attempts",0)))
            rows.append(row);outcomes[outcome]+=1;scenarios[scenario][outcome]+=1
            totals.update({k:v for k,v in row.items() if isinstance(v,int)})
            if outcome=="success":totals["successful_frames"]+=n;totals["successful_horizon_windows"]+=len(vh)
            if key in train:pool.extend(pri.tolist())
    probs=sampling_probabilities(pool,rho,exponent) if pool else np.array([])
    return dict(horizon=horizon,episodes=len(rows),outcomes=dict(outcomes),by_scenario={k:dict(v) for k,v in scenarios.items()},
                totals=dict(totals),training_pool=len(pool),priority_effective_sample_size=float(1/(probs**2).sum()) if len(probs) else None,
                rows=rows)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",required=True);p.add_argument("--horizon",type=int,default=10)
    p.add_argument("--rho",type=float,default=.7);p.add_argument("--exponent",type=float,default=1);p.add_argument("--split-seed",type=int,default=42)
    p.add_argument("--output");a=p.parse_args();result=analyze(a.data,a.horizon,a.rho,a.exponent,a.split_seed)
    report=json.dumps(result,indent=2);print(report)
    if a.output:
        from pathlib import Path
        out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(report)
