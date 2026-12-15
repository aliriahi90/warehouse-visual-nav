"""Compare requested versus measured motion during the tail of each episode."""
import argparse,json
import h5py
import numpy as np

def diagnose(path,tail_seconds=10):
    rows=[]
    with h5py.File(path,"r") as f:
        dt=float(f.attrs.get("dt",.1))
        for key,g in sorted(f.items()):
            if not key.startswith("episode_"):continue
            n=len(g["action"]);sl=slice(max(0,n-int(tail_seconds/dt)),n)
            pose=g["pose"][sl];state=g["state"][sl]
            action=g["executed_action" if "executed_action" in g else "action"][sl]*[1.2,1.5]
            path_length=float(np.linalg.norm(np.diff(pose[:,:2],axis=0),axis=1).sum())
            rows.append(dict(episode=key,outcome=str(g.attrs["outcome"]),steps=n,tail_path_m=path_length,
                tail_yaw_rad=float(np.abs(np.diff(np.unwrap(pose[:,2]))).sum()),
                command_abs_mean=np.abs(action).mean(axis=0).tolist(),measured_abs_mean=np.abs(state[:,2:]).mean(axis=0).tolist(),
                final_waypoint_distance_m=float(np.linalg.norm(state[-1,:2])),blocked_frames=int(g["blocked"][sl].sum()),
                contact_force_max=float(g["contact_force"][sl].max()) if "contact_force" in g else None))
    return rows
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",required=True);p.add_argument("--tail-seconds",type=float,default=10)
    a=p.parse_args()
    if a.tail_seconds<=0:p.error("positive tail duration required")
    print(json.dumps(diagnose(a.data,a.tail_seconds),indent=2))
