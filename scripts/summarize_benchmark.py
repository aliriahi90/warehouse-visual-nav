"""Combine separately matched experiment conditions without pooling incompatible routes."""
import argparse,csv,json
from pathlib import Path
from scripts.compare_hybrid import compare_hybrid
from scripts.compare_navigation import compare

def main():
    p=argparse.ArgumentParser();p.add_argument("--manifest",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    spec=json.loads(Path(a.manifest).read_text())
    if not spec or not isinstance(spec,dict):raise ValueError("Manifest must map condition names to named report paths")
    result={};table=[]
    for condition,paths in spec.items():
        entries=[(name,json.loads(Path(path).read_text())) for name,path in paths.items()]
        summary=compare_hybrid(entries) if any(r.get("policy")=="uncertainty-evaluation" for _,r in entries) else compare(entries)
        result[condition]=summary
        for name,r in summary["runs"].items():
            i=r.get("interventions",{});ci=r["success_ci95"]
            table.append(dict(condition=condition,method=name,episodes=r["n"],success_rate=r["success_rate"],
                success_ci95_low=ci[0],success_ci95_high=ci[1],collision_rate=r["collision_rate"],
                timeout_rate=r["counts"].get("timeout",0)/r["n"],stagnation_rate=r["counts"].get("stagnation",0)/r["n"],
                mean_success_time_s=r["mean_success_time_s"],planned_path_success_score=r["planned_path_success_score"],
                median_episode_p95_inference_ms=r["median_episode_p95_inference_ms"],intervention_fraction=i.get("intervention_fraction"),
                fallback_fraction=i.get("fallback_fraction"),stop_fraction=i.get("stop_fraction"),unsafe_proposal_fraction=i.get("unsafe_proposal_fraction")))
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False))
    with out.with_suffix(".csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    print(f"Saved {out} and {out.with_suffix('.csv')} ({len(table)} method-condition rows)")
if __name__=="__main__":main()
