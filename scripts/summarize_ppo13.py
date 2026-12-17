"""Held-out matched success curves and normalized area under the learning curve."""
import argparse
from pathlib import Path
import numpy as np
from scripts.compare_navigation import compare,validate,same_scenarios,summarize
from warehouse_nav.rl.ppo13_common import MODES,read_json,atomic_json


def normalized_auc(steps,values):
    x=np.asarray(steps,dtype=float);y=np.asarray(values,dtype=float)
    if x.ndim!=1 or y.shape!=x.shape or len(x)<2 or x[0]!=0 or not (np.diff(x)>0).all() or not np.isfinite(y).all():
        raise ValueError("Invalid learning curve")
    return float(np.sum(np.diff(x)*(y[1:]+y[:-1])*.5)/x[-1])


def analyze(reports):
    by={}
    for report in reports:
        st=report["policy_settings"];key=(st["train_seed"],st["mode"],st["actual_steps"])
        if key in by:raise ValueError("Duplicate checkpoint report")
        by[key]=report
    seeds=sorted({k[0] for k in by});steps=sorted({k[2] for k in by})
    if not seeds or not steps or steps[0]!=0:raise ValueError("Missing zero-step evaluations")
    base=next(iter(by.values()));fixture=validate(base)
    for report in by.values():
        same_scenarios(fixture,validate(report))
        if report["scenario_hash"]!=base["scenario_hash"]:raise ValueError("Scenario hashes mismatch")
    curves={};paired={}
    for seed in seeds:
        curves[str(seed)]={};paired[str(seed)]={}
        for mode in MODES:
            points=[]
            for t in steps:
                # Zero residual is exactly the warm BC actor, established in
                # training numerical gate; reuse its actual evaluated report.
                k=(seed,"warm" if mode=="residual" and t==0 else mode,t)
                report=by[k]
                point=summarize(report["episodes"]);point.update(step=t,source="warm0" if mode=="residual" and t==0 else mode)
                points.append(point)
            curves[str(seed)][mode]=dict(points=points,auc_success=normalized_auc(steps,[p["success_rate"] for p in points]))
        for t in steps:
            rs=[(mode,by[seed,"warm" if mode=="residual" and t==0 else mode,t]) for mode in MODES]
            paired[str(seed)][str(t)]=compare(rs)
    summary={}
    for mode in MODES:
        rates=np.array([[p["success_rate"] for p in curves[str(seed)][mode]["points"]] for seed in seeds])
        collision=np.array([[p["collision_rate"] for p in curves[str(seed)][mode]["points"]] for seed in seeds])
        auc=[curves[str(seed)][mode]["auc_success"] for seed in seeds]
        summary[mode]=dict(mean_success=rates.mean(0).tolist(),std_success=rates.std(0,ddof=1).tolist() if len(seeds)>1 else None,
            mean_collision=collision.mean(0).tolist(),mean_auc_success=float(np.mean(auc)),std_auc_success=float(np.std(auc,ddof=1)) if len(seeds)>1 else None)
    differences=[curves[str(s)]["warm"]["auc_success"]-curves[str(s)]["scratch"]["auc_success"] for s in seeds]
    return dict(steps=steps,train_seeds=seeds,scenario_hash=base["scenario_hash"],episodes_per_checkpoint=len(fixture),
        per_seed=curves,paired_vs_scratch=paired,summary=summary,
        warm_minus_scratch_auc_by_seed=differences,mean_warm_minus_scratch_auc=float(np.mean(differences)),
        note="Scratch actor shares frozen imitation representation; residual has different bounded action parameterization. Residual step 0 reuses warm step 0.")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--reports-dir",required=True);a=p.parse_args()
    out=Path(a.reports_dir);files=sorted(out.glob("*_s*_t*.json"))
    if not files:raise ValueError("No evaluation reports")
    result=analyze([read_json(f) for f in files])
    atomic_json(out/"learning_curves.json",result)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
        for mode in MODES:
            s=result["summary"][mode];x=np.asarray(result["steps"])
            y=np.asarray(s["mean_success"])*100
            line=axes[0].plot(x,y,marker="o",label=mode)[0]
            if s["std_success"] is not None:
                sd=np.asarray(s["std_success"])*100
                axes[0].fill_between(x,np.clip(y-sd,0,100),np.clip(y+sd,0,100),alpha=.15,color=line.get_color())
            axes[1].plot(x,np.asarray(s["mean_collision"])*100,marker="o",label=mode,color=line.get_color())
        for ax,title in zip(axes,("Navigation success (%)","Measured collision (%)")):
            ax.set(title=title,xlabel="PPO environment transitions",ylim=(-2,102));ax.grid(alpha=.2);ax.legend()
        fig.savefig(out/"learning_curves.png",dpi=180);plt.close(fig)
    except ImportError:print("Matplotlib unavailable; JSON is complete")
    print({k:result[k] for k in ("steps","train_seeds","summary","mean_warm_minus_scratch_auc")})
if __name__=="__main__":main()
