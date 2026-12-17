"""Summarize matched controller outcomes and traffic-specific diagnostics."""
import argparse,csv,json
from collections import Counter
from pathlib import Path
import numpy as np
from scripts.compare_navigation import compare,validate

def metrics(report):
    rows=report["episodes"];counts=Counter();steps=0
    snapshot=predictive=ttc=0;all_clearances=[];switches=0
    for r in rows:
        n=r["steps"]
        if any(len(r[key])!=n for key in ("controller_sources","snapshot_unsafe","predictive_unsafe","intervention_reasons","commands")):
            raise ValueError("Step trace mismatch")
        if any(len(r[key])!=n+1 for key in ("trajectory","actor_trajectory","actor_velocities","traffic_clearance_m","ttc_s")):
            raise ValueError("State trace mismatch")
        error=r.get("max_actor_nonterminal_tracking_error_m",r["max_actor_tracking_error_m"])
        if not np.isfinite(error) or error>.08:
            raise ValueError("Actor tracking outside tolerance")
        if r["outcome"]!="collision" and r["max_actor_tracking_error_m"]>.08:
            raise ValueError("Only measured terminal collisions may exceed actor tracking tolerance")
        if "yielding_diagnostics" in r and len(r["yielding_diagnostics"])!=n:
            raise ValueError("Yielding trace mismatch")
        if "rgbd_shadow" in r and len(r["rgbd_shadow"])!=n:
            raise ValueError("Shadow trace mismatch")
        steps+=n;counts.update(r["controller_sources"])
        switches+=sum(x!=y for x,y in zip(r["controller_sources"],r["controller_sources"][1:]))
        snapshot+=sum(r["snapshot_unsafe"]);predictive+=sum(r["predictive_unsafe"]);ttc+=r["ttc_warning_steps"]
        all_clearances.append(r["min_traffic_clearance_m"])
    if not steps:raise ValueError("Empty trajectory")
    return dict(near_miss_episode_rate=float(np.mean([r["near_miss"] for r in rows])),
                disc_overlap_episode_rate=float(np.mean([r["disc_overlap"] for r in rows])),
                median_episode_min_clearance_m=float(np.median(all_clearances)),
                worst_clearance_m=float(min(all_clearances)),
                ttc_warning_fraction=ttc/steps,learned_fraction=counts["learned"]/steps,
                expert_fraction=counts["expert"]/steps,fallback_fraction=counts["fallback"]/steps,
                stop_fraction=counts["stop"]/steps,snapshot_unsafe_fraction=snapshot/steps,
                predictive_unsafe_fraction=predictive/steps,controller_switches=switches,
                no_safe_plan_fraction=sum(r.get("no_safe_plan_steps",0) for r in rows)/steps if all("yielding_diagnostics" in r for r in rows) else None,
                max_actor_tracking_error_m=max(r["max_actor_tracking_error_m"] for r in rows))

def compare_traffic(reports):
    baseline=reports[0][1];modes=set();learned_settings=None
    for name,r in reports:
        if r.get("policy")!="dynamic-traffic":raise ValueError("Expected dynamic traffic report")
        if r["mode"] in modes:raise ValueError("Duplicate evaluated mode")
        modes.add(r["mode"])
        if r.get("scenario_hash")!=baseline.get("scenario_hash") or r["manifest"]!=baseline["manifest"]:
            raise ValueError("Traffic fixtures/scene differ")
        common={k:v for k,v in r["settings"].items() if k!="gate"}
        if common!={k:v for k,v in baseline["settings"].items() if k!="gate"}:raise ValueError("Guard settings differ")
        if r["settings"]["gate"] is not None:
            if learned_settings is None:learned_settings=r["settings"]["gate"]
            if learned_settings!=r["settings"]["gate"]:raise ValueError("Learned checkpoint/calibration settings differ")
        fixture={f["seed"]:f for f in r["manifest"]["fixtures"]}
        for row in validate(r).values():
            if row["fixture"]!=fixture[row["seed"]]:raise ValueError("Actor track mismatch")
    report=compare(reports)
    for name,r in reports:report["runs"][name]["traffic"]=metrics(r)
    report["warnings"].append("Traffic actor is scripted, and analytic scan plus privileged actor state are not deployed sensors. Disc overlap and TTC are diagnostics, not mesh-contact labels.")
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument("--reports",nargs="+",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    data=[(Path(x).stem,json.loads(Path(x).read_text())) for x in a.reports]
    result=compare_traffic(data)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    content=json.dumps(result,indent=2,allow_nan=False);out.write_text(content);print(content)
    rows=[]
    for name,r in result["runs"].items():
        row=dict(method=name,episodes=r["n"],success_rate=r["success_rate"],collision_rate=r["collision_rate"],
                 mean_success_time_s=r["mean_success_time_s"],median_episode_p95_inference_ms=r["median_episode_p95_inference_ms"])
        row.update(r["traffic"]);rows.append(row)
    with out.with_suffix(".csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
if __name__=="__main__":main()
