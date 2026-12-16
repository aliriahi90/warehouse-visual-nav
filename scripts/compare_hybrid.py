"""Matched closed-loop ablations with explicit intervention/latency diagnostics."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from scripts.compare_navigation import compare

def intervention_summary(report):
    rows=report["episodes"];counts=Counter();reasons=Counter()
    unsafe=gate=invalid=n=switches=0;scores=[]
    for row in rows:
        steps=row["steps"];sources=row["controller_sources"]
        trace=[sources,row["intervention_reasons"],row["disagreement"],row["unsafe_proposal"],row["gate_active"]]
        if any(len(x)!=steps for x in trace):raise ValueError("Trace length mismatch")
        if set(sources)-{"learned","fallback","stop"}:raise ValueError("Unknown source")
        counts.update(sources);reasons.update(row["intervention_reasons"]);n+=steps
        switches+=sum(x!=y for x,y in zip(sources,sources[1:]))
        unsafe+=sum(row["unsafe_proposal"]);gate+=sum(row["gate_active"]);invalid+=sum(x is None for x in row["disagreement"])
        scores.extend(x for x in row["disagreement"] if x is not None)
    if not n:raise ValueError("No evaluation steps")
    return dict(steps=n,learned_fraction=counts["learned"]/n,fallback_fraction=counts["fallback"]/n,
                stop_fraction=counts["stop"]/n,intervention_fraction=(counts["fallback"]+counts["stop"])/n,
                unsafe_proposal_fraction=unsafe/n,gate_active_fraction=gate/n,invalid_prediction_fraction=invalid/n,
                source_switches=switches,reason_counts=dict(reasons),mean_disagreement=float(np.mean(scores)) if scores else None,
                latency_note="Control computation includes image encoding, sampling, analytic diagnostic and fallback when invoked; excludes simulation step.")

def compare_hybrid(reports):
    result=compare(reports)
    h=[(name,r) for name,r in reports if r.get("policy")=="uncertainty-evaluation"]
    if not h:raise ValueError("No hybrid reports")
    modes=set();base=h[0][1]
    for name,r in h:
        if r["mode"] in modes:raise ValueError("Duplicate controller mode")
        modes.add(r["mode"])
        if r["settings"]!=base["settings"] or r["sensor_mode"]!=base["sensor_mode"]:
            raise ValueError("Predictor/calibration/gate/sensor settings differ")
        result["runs"][name]["interventions"]=intervention_summary(r)
    for _,r in reports:
        if r.get("policy") in ("bc","ppo") and r.get("sensor_mode","full")!=base["sensor_mode"]:
            raise ValueError("Learned baseline sensor modes differ")
    result["uncertainty_modes"]=sorted(modes)
    result["warnings"].append("Analytic static-scan feasibility is only a simulation diagnostic; interventions are not certified safety.")
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--reports",nargs="+",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    data=[(Path(x).stem,json.loads(Path(x).read_text())) for x in a.reports]
    result=compare_hybrid(data)
    text=json.dumps(result,indent=2,allow_nan=False);print(text);p=Path(a.output);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text)
if __name__=="__main__":main()
