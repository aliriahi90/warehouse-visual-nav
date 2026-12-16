"""Sequential subprocess driver; no PowerShell script execution policy change."""
import argparse,json,subprocess,sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",action="append",default=None);p.add_argument("--calibration",default="runs/flow_uncertainty_calibration.json")
    p.add_argument("--samples",type=int,default=6);p.add_argument("--flow-steps",type=int,default=8)
    p.add_argument("--episodes",type=int,default=3);p.add_argument("--seed",type=int,default=41000)
    p.add_argument("--types",nargs="+",choices=["crossing","oncoming","slow_lead"],default=["crossing","oncoming","slow_lead"])
    p.add_argument("--modes",nargs="+",choices=["raw","snapshot","predictive","hybrid","expert","expert-predictive"],
                   default=["raw","snapshot","predictive","hybrid","expert"])
    p.add_argument("--prediction-horizon",type=float,default=1.5)
    p.add_argument("--max-steps",type=int,default=600);p.add_argument("--output-dir",required=True)
    a=p.parse_args()
    if len(set(a.modes))!=len(a.modes) or len(a.modes)<2:p.error("Choose at least two unique modes")
    if len(set(a.types))!=len(a.types) or min(a.episodes,a.samples,a.flow_steps,a.max_steps)<1:p.error("Invalid schedule")
    if a.seed<0 or not 0<a.prediction_horizon<=5:p.error("Invalid seed or horizon")
    checkpoints=a.checkpoint or ["runs/dino_flow_h10.pt"]
    if any(not m.startswith("expert") for m in a.modes):
        for x in [*checkpoints,a.calibration]:
            if not Path(x).is_file():raise FileNotFoundError(x)
    out=Path(a.output_dir)
    out.mkdir(parents=True,exist_ok=False)
    common=["--headless","--episodes",str(a.episodes),"--seed",str(a.seed),"--max-steps",str(a.max_steps),
            "--prediction-horizon",str(a.prediction_horizon),"--types",*a.types]
    paths=[]
    for m in a.modes:
        path=out/f"{m}.json"
        cmd=[sys.executable,"-u","-m","scripts.evaluate_traffic",*common,"--mode",m,"--output",str(path)]
        if not m.startswith("expert"):
            for x in checkpoints:cmd.extend(["--checkpoint",x])
            cmd.extend(["--calibration",a.calibration,"--samples",str(a.samples),"--flow-steps",str(a.flow_steps)])
        print(f"Running {m}: {' '.join(cmd)}",flush=True)
        subprocess.run(cmd,check=True)
        paths.append(str(path))
        (out/"completed_reports.json").write_text(json.dumps(paths,indent=2))
    subprocess.run([sys.executable,"-m","scripts.compare_traffic","--reports",*paths,"--output",str(out/"benchmark.json")],check=True)
if __name__=="__main__":main()
