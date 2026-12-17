"""Matched scenario evaluation report, with uncertainty and paired comparisons."""
import argparse,json,math
from collections import Counter
from pathlib import Path
import numpy as np

def wilson(k,n,z=1.95996398454):
    p=k/n;denom=1+z*z/n;mid=(p+z*z/(2*n))/denom
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return [max(0.,mid-half),min(1.,mid+half)]

def validate(r):
    rows=r["episodes"]
    if len(rows)!=r["requested_episodes"] or not rows:raise ValueError("Incomplete evaluation")
    if any(x["outcome"] not in ("success","collision","timeout","stagnation") for x in rows):raise ValueError("Interrupted/invalid outcome")
    by_seed={int(x["seed"]):x for x in rows}
    if len(by_seed)!=len(rows):raise ValueError("Duplicate scenario seed")
    return by_seed

def same_scenarios(a,b):
    if a.keys()!=b.keys():raise ValueError("Evaluation seeds differ")
    for k,x in a.items():
        y=b[k]
        if x["scenario"]!=y["scenario"] or not np.allclose(x["goal"],y["goal"],atol=1e-5,rtol=0) or not np.isclose(x["planned_length"],y["planned_length"],atol=1e-5):
            raise ValueError(f"Scenario mismatch at seed {k}")
        if "requested_start" in x and "requested_start" in y:
            if not np.allclose(x["requested_start"],y["requested_start"],atol=1e-5,rtol=0):raise ValueError(f"Requested start mismatch at {k}")
        else:
            # Old reports only record measured pose; modest physics-reset tolerance.
            diff=np.asarray(x["start"])-np.asarray(y["start"])
            if np.linalg.norm(diff[:2])>.10 or abs((diff[2]+np.pi)%(2*np.pi)-np.pi)>.10:
                raise ValueError(f"Measured start mismatch at {k}")

def summarize(rows):
    n=len(rows);success=[r for r in rows if r["outcome"]=="success"];counts=Counter(r["outcome"] for r in rows)
    def mean(rs,key):return float(np.mean([r[key] for r in rs])) if rs else None
    scenarios={}
    for name in sorted(set(r["scenario"] for r in rows)):
        subset=[r for r in rows if r["scenario"]==name];scenarios[name]={"success":sum(r["outcome"]=="success" for r in subset),"n":len(subset)}
    lat=[r["p95_inference_ms"] for r in rows if r.get("p95_inference_ms") is not None]
    result=dict(n=n,counts=dict(counts),success_rate=len(success)/n,success_ci95=wilson(len(success),n),
        collision_rate=counts["collision"]/n,mean_success_time_s=mean(success,"sim_seconds"),mean_success_path_m=mean(success,"path_length"),
        mean_final_distance_m=mean(rows,"final_distance"),median_episode_p95_inference_ms=float(np.median(lat)) if lat else None,
        planned_path_success_score=float(np.mean([min(1.,r["planned_length"]/max(r["path_length"],1e-6)) if r["outcome"]=="success" else 0. for r in rows])),
        by_scenario=scenarios)
    if all("plan_calls" in r for r in rows):
        result.update(total_plan_calls=sum(r["plan_calls"] for r in rows),
            plan_calls_per_sim_second=sum(r["plan_calls"] for r in rows)/max(.1,sum(r["sim_seconds"] for r in rows)),
            median_episode_p95_plan_ms=float(np.median([r["p95_plan_ms"] for r in rows if r["p95_plan_ms"] is not None])) if any(r["p95_plan_ms"] is not None for r in rows) else None,
            mean_policy_ms_per_step=sum(r["mean_policy_ms_per_step"]*r["steps"] for r in rows if r["mean_policy_ms_per_step"] is not None)/max(1,sum(r["steps"] for r in rows)))
    return result

def compare(reports):
    if len(reports)<2:raise ValueError("Supply at least two reports")
    entries=[(name,report,validate(report)) for name,report in reports]
    base_name,base,first=entries[0];out={"baseline":base_name,"runs":{},"paired_vs_baseline":{},"warnings":[]}
    for name,report,rows in entries:
        if name in out["runs"]:raise ValueError("Duplicate report names")
        same_scenarios(first,rows)
        if base.get("scenario_hash") and report.get("scenario_hash"):
            if base["scenario_hash"]!=report["scenario_hash"]:raise ValueError("Environment or evaluation configuration mismatch")
        elif name!=base_name:out["warnings"].append(f"{name}: legacy report; exact scene/config hash not available")
        out["runs"][name]=summarize(list(rows.values()))
        if name!=base_name:
            better=sum(first[k]["outcome"]!="success" and rows[k]["outcome"]=="success" for k in first)
            worse=sum(first[k]["outcome"]=="success" and rows[k]["outcome"]!="success" for k in first)
            discord=better+worse
            p=min(1.,2*sum(math.comb(discord,i) for i in range(min(better,worse)+1))/2**discord) if discord else 1.
            out["paired_vs_baseline"][name]=dict(improved_episodes=better,regressed_episodes=worse,
                success_rate_difference=(better-worse)/len(first),exact_mcnemar_p=p)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--reports",nargs="+",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    r=compare([(Path(x).stem,json.loads(Path(x).read_text())) for x in a.reports])
    text=json.dumps(r,indent=2);print(text);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(text)
if __name__=="__main__":main()
