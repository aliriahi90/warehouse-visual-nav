"""Summarize shadow tracking traces. FOV is a projection diagnostic, not visibility GT."""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np

def summarize(rows):
    frames=[f for r in rows for f in r["rgbd_shadow"]]
    if not frames:raise ValueError("Empty shadow tracking trace")
    def stats(xs):
        return dict(n=len(xs),mean=float(np.mean(xs)) if xs else None,
                    median=float(np.median(xs)) if xs else None,p90=float(np.percentile(xs,90)) if xs else None)
    def group(fs):
        confirmed=[f for f in fs if f["status"] in ("observed","coasting")]
        detected=[f for f in fs if f["detected"]]
        errors=[f["position_error_m"] for f in confirmed if f["position_error_m"] is not None]
        velocities=[f["velocity_error_mps"] for f in confirmed if f["velocity_error_mps"] is not None]
        return dict(frames=len(fs),detection_fraction=len(detected)/len(fs) if fs else None,
                    confirmed_track_fraction=len(confirmed)/len(fs) if fs else None,
                    status_counts=dict(Counter(f["status"] for f in fs)),
                    position_error_m=stats(errors),velocity_error_mps=stats(velocities),
                    confirmed_error_over_0_75m=sum(x>.75 for x in errors)/len(errors) if errors else None,
                    detector_filter_latency_ms=stats([f["latency_ms"] for f in fs]))
    return dict(all_frames=group(frames),center_in_fov_12m=group([f for f in frames if f["gt_center_in_fov_12m"]]),
                by_range_in_fov={f"{lo}-{hi}m":group([f for f in frames if f["gt_center_in_fov_12m"] and lo<=f["gt_range_m"]<hi]) for lo,hi in [(0,2),(2,4),(4,8),(8,12)]},
                by_scenario={name:group([f for r in rows if r["scenario"]==name for f in r["rgbd_shadow"]]) for name in sorted(set(r["scenario"] for r in rows))},
                limitation="FOV center projection does not establish unoccluded visibility. Error statistics are conditional on confirmed tracks; report coverage with accuracy. Color segmentation is a synthetic baseline; covariance is uncalibrated.")

def main():
    p=argparse.ArgumentParser();p.add_argument("--reports",nargs="+",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    result={}
    for name in a.reports:
        report=json.loads(Path(name).read_text());rows=report["episodes"]
        if len(rows)!=report["requested_episodes"] or not all(len(r.get("rgbd_shadow",[]))==r["steps"] for r in rows):
            raise ValueError(f"Incomplete or missing shadow traces: {name}")
        result[name]=summarize(rows)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    content=json.dumps(result,indent=2,allow_nan=False);out.write_text(content);print(content)
if __name__=="__main__":main()
