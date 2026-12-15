"""Audit DAgger collection before aggregation; no RGB-D loading needed."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np,h5py

def analyze(path):
    counts=Counter();outcomes=Counter();rows=[];eligible_disagreement=[]
    with h5py.File(path,"r") as f:
        if f.attrs.get("schema")!="warehouse-dagger-v1":raise ValueError("Expected DAgger input")
        metadata=json.loads(f.attrs["collection_config"])
        if any(k.startswith("pending_") for k in f):raise ValueError("Resume incomplete collection first")
        for key,g in sorted(f.items()):
            if not key.startswith("episode_"):continue
            n=len(g["action"]);events=Counter(str(v) for v in np.asarray(g["event_type"]).astype(str))
            valid=np.asarray(g["valid_label"],bool);disagreement=np.asarray(g["disagreement"],float)
            c=dict(steps=n,valid_labels=int(valid.sum()),invalid_labels=int((~valid).sum()),**{k+"_steps":int(v) for k,v in events.items()})
            counts.update(c);outcome=str(g.attrs["outcome"]);outcomes[outcome]+=1;eligible_disagreement.extend(disagreement[valid].tolist())
            rows.append(dict(episode=key,scenario=str(g.attrs["scenario_type"]),outcome=outcome,**c))
    d=np.asarray(eligible_disagreement);n=counts["steps"]
    return dict(metadata=metadata,episodes=len(rows),outcomes=dict(outcomes),totals=dict(counts),
                student_execution_fraction=counts["student_steps"]/n if n else None,
                intervention_fraction=(counts["shield_expert_steps"]+counts["shield_stop_steps"])/n if n else None,
                eligible_disagreement_median=float(np.median(d)) if len(d) else None,
                eligible_disagreement_p95=float(np.percentile(d,95)) if len(d) else None,rows=rows)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",required=True);p.add_argument("--output");a=p.parse_args();r=analyze(a.data)
    s=json.dumps(r,indent=2);print(s)
    if a.output:
        out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(s)
