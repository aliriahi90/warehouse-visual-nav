"""Optional offline trajectory/clearance diagnostics (requires matplotlib)."""
import argparse,json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument("--report",required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--output",required=True);a=p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    report=json.loads(Path(a.report).read_text())
    if report.get("policy")!="dynamic-traffic":raise ValueError("Expected dynamic traffic report")
    row=next((x for x in report["episodes"] if x["seed"]==a.seed),None)
    if row is None:raise ValueError("Episode seed not found")
    fig,ax=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    route=ax[0,0];robot=np.array(row["trajectory"]);actor=np.array(row["actor_trajectory"])
    for cx,cy,l,w in report["manifest"]["scene"]["actual_obstacles"]:
        route.add_patch(Rectangle((cx-l/2,cy-w/2),l,w,facecolor="#aeb8c5",edgecolor="#64748b"))
    f=row["fixture"];track=f["track"]
    route.plot([f["start"][0],f["goal"][0]],[f["start"][1],f["goal"][1]],"--",color="#2563eb",alpha=.4,label="Robot reference")
    route.plot([track["start"][0],track["end"][0]],[track["start"][1],track["end"][1]],"--",color="#d97706",alpha=.5,label="Actor reference")
    route.plot(robot[:,0],robot[:,1],color="#2563eb",label="Robot actual")
    route.plot(actor[:,0],actor[:,1],color="#d97706",label="Actor actual")
    route.scatter([robot[0,0],actor[0,0]],[robot[0,1],actor[0,1]],c=["#2563eb","#d97706"],marker="o")
    route.scatter([robot[-1,0],actor[-1,0]],[robot[-1,1],actor[-1,1]],c=["#2563eb","#d97706"],marker="x")
    route.set(xlim=(-15,15),ylim=(-10,10),xlabel="x (m)",ylabel="y (m)",title="Top-down trajectories",aspect="equal")
    route.legend(fontsize=7,loc="upper right")
    t=np.arange(len(robot))*.1
    ax[0,1].plot(t,row["traffic_clearance_m"],color="#2563eb")
    ax[0,1].axhline(.2,ls="--",color="#d97706",label="Near-miss proxy")
    ax[0,1].axhline(0,ls=":",color="#dc2626",label="Bounding-disc overlap")
    ax[0,1].set(xlabel="Simulation time (s)",ylabel="Clearance (m)",title="Traffic separation");ax[0,1].legend(fontsize=8)
    ax[1,0].plot(t,[np.nan if x is None else min(x,10) for x in row["ttc_s"]],color="#7c3aed")
    ax[1,0].axhline(2,ls="--",color="#d97706")
    ax[1,0].set(xlabel="Simulation time (s)",ylabel="TTC (s, capped at 10)",title="Constant-velocity TTC (gaps = no predicted impact)")
    codes={"learned":0,"fallback":1,"stop":2,"expert":3};src=[codes[x] for x in row["controller_sources"]]
    ax[1,1].step(t[:-1],src,where="post",color="#2563eb")
    ax[1,1].set(xlabel="Simulation time (s)",title="Controller source",yticks=list(codes.values()),yticklabels=list(codes))
    fig.suptitle(f"{report['mode']} | {row['scenario']} | seed {a.seed} | {row['outcome']}")
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=160);plt.close(fig)
    print(f"Saved {out}")
if __name__=="__main__":main()
