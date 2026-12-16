"""Analyze raw evaluation traces without launching Isaac or loading model weights."""
import argparse,json
from pathlib import Path
import numpy as np

def diagnose(report,tail_seconds=10.):
    rows=[]
    for r in report["episodes"]:
        traj=np.asarray(r["trajectory"],float);cmd=np.asarray(r["commands"],float)
        if len(traj)!=len(cmd)+1 or not len(cmd):raise ValueError("Missing or misaligned trajectory commands")
        n=min(len(cmd),max(1,round(tail_seconds/.1)));p=traj[-n-1:];a=cmd[-n:]
        delta=np.diff(p,axis=0);yaw=np.unwrap(p[:,2]);heading=np.abs(np.diff(yaw))
        # Signed displacement along previous body heading.
        measured_v=(np.cos(p[:-1,2])*delta[:,0]+np.sin(p[:-1,2])*delta[:,1])/.1
        measured_w=np.diff(yaw)/.1;si=a*np.array([1.2,1.5]);dist=np.linalg.norm(p[:,:2]-np.asarray(r["goal"]),axis=1)
        path=float(np.linalg.norm(delta[:,:2],axis=1).sum());rotation=float(heading.sum());net_turn=float(abs(yaw[-1]-yaw[0]))
        if r["outcome"]=="success":kind="success"
        elif r["outcome"]=="collision":kind="collision"
        elif path<.15 and rotation<.3:
            kind="command_tracking_or_contact_stall" if np.abs(si).mean(0).max()>.15 else "low_command_stall"
        elif path<.3 and net_turn<.3 and rotation>1.5:kind="angular_oscillation"
        elif dist[0]-dist[-1]<.05:kind="not_progressing_or_detour"
        else:kind="still_progressing"
        rows.append(dict(seed=r["seed"],scenario=r["scenario"],outcome=r["outcome"],tail_classification=kind,
            tail_path_m=path,tail_abs_yaw_rad=rotation,tail_goal_progress_m=float(dist[0]-dist[-1]),
            command_si_abs_mean=np.abs(si).mean(0).tolist(),measured_si_abs_mean=[float(np.abs(measured_v).mean()),float(np.abs(measured_w).mean())],
            mean_forward_cmd=float(si[:,0].mean()),negative_forward_fraction=float((si[:,0]<-.02).mean()),
            final_distance_m=float(dist[-1])))
    from collections import Counter
    return dict(policy=report.get("policy"),checkpoint=report.get("checkpoint"),counts=dict(Counter(r["tail_classification"] for r in rows)),rows=rows)
def main():
    p=argparse.ArgumentParser();p.add_argument("--report",required=True);p.add_argument("--output",required=True);p.add_argument("--tail-seconds",type=float,default=10.);a=p.parse_args()
    if a.tail_seconds<=0:p.error("Positive tail duration required")
    r=diagnose(json.loads(Path(a.report).read_text()),a.tail_seconds);t=json.dumps(r,indent=2);print(t);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(t)
if __name__=="__main__":main()
