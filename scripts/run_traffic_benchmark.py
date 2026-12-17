"""Sequential subprocess driver; no PowerShell script execution policy change."""
import argparse,json,subprocess,sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",action="append",default=None);p.add_argument("--calibration",default="runs/flow_uncertainty_calibration.json")
    p.add_argument("--policy-device",default="cuda:0",help="Learned model device")
    p.add_argument("--physics-device",default="cuda:0",help="Isaac Lab physics device; CUDA is recommended")
    p.add_argument("--samples",type=int,default=6);p.add_argument("--flow-steps",type=int,default=8)
    p.add_argument("--episodes",type=int,default=3);p.add_argument("--seed",type=int,default=41000)
    p.add_argument("--types",nargs="+",choices=["crossing","oncoming","slow_lead"],default=["crossing","oncoming","slow_lead"])
    p.add_argument("--modes",nargs="+",choices=["raw","snapshot","predictive","hybrid","expert","expert-predictive","yielding","hybrid-yielding","expert-yielding","estimated-yielding","estimated-hybrid-yielding","expert-estimated-yielding","oracle-rgbd-yielding","oracle-rgbd-hybrid-yielding"],
                   default=["raw","snapshot","predictive","hybrid","expert"])
    p.add_argument("--prediction-horizon",type=float,default=1.5)
    p.add_argument("--shadow-rgbd",action="store_true")
    p.add_argument("--shadow-checkpoint")
    p.add_argument("--detector-checkpoint")
    p.add_argument("--actor-color",choices=["red","blue","green","yellow","purple","gray","white","teal"],default="red")
    p.add_argument("--lighting",choices=["normal","dim","bright"],default="normal")
    p.add_argument("--max-steps",type=int,default=600);p.add_argument("--output-dir",required=True)
    a=p.parse_args()
    if a.shadow_checkpoint and (not a.shadow_rgbd or not Path(a.shadow_checkpoint).is_file()):p.error("Provide an existing --shadow-checkpoint with --shadow-rgbd")
    if any("estimated" in m for m in a.modes) and (not a.detector_checkpoint or not Path(a.detector_checkpoint).is_file()):p.error("Estimated modes require an existing --detector-checkpoint")
    if len(set(a.modes))!=len(a.modes) or len(a.modes)<2:p.error("Choose at least two unique modes")
    if len(set(a.types))!=len(a.types) or min(a.episodes,a.samples,a.flow_steps,a.max_steps)<1:p.error("Invalid schedule")
    if a.seed<0 or not 0<a.prediction_horizon<=5:p.error("Invalid seed or horizon")
    checkpoints=a.checkpoint or ["runs/dino_flow_h10.pt"]
    if any(not m.startswith("expert") for m in a.modes):
        for x in [*checkpoints,a.calibration]:
            if not Path(x).is_file():raise FileNotFoundError(x)
    out=Path(a.output_dir)
    out.mkdir(parents=True,exist_ok=False)
    preflight=out/"preflight.json"
    print("[traffic] Running mandatory locomotion and actor preflight...",flush=True)
    subprocess.run([sys.executable,"-u","-m","scripts.test_traffic","--headless","--device",a.physics_device,"--output",str(preflight)],check=True)
    check=json.loads(preflight.read_text())
    if (not check.get("passed") or check.get("actor_model")!="dynamic-bounded-velocity-v2"
            or check.get("physics_device")!=a.physics_device):
        raise RuntimeError("Missing or failed traffic preflight; no benchmark modes started")
    common=["--headless","--device",a.physics_device,"--episodes",str(a.episodes),"--seed",str(a.seed),"--max-steps",str(a.max_steps),
            "--prediction-horizon",str(a.prediction_horizon),"--actor-color",a.actor_color,"--lighting",a.lighting,"--types",*a.types]
    if a.shadow_rgbd:common.append("--shadow-rgbd")
    if a.shadow_checkpoint:common.extend(["--shadow-checkpoint",a.shadow_checkpoint])
    if a.detector_checkpoint:common.extend(["--detector-checkpoint",a.detector_checkpoint])
    paths=[]
    for m in a.modes:
        path=out/f"{m}.json"
        cmd=[sys.executable,"-u","-m","scripts.evaluate_traffic",*common,"--mode",m,"--output",str(path)]
        if m.startswith("expert") and (a.shadow_checkpoint or a.detector_checkpoint):cmd.extend(["--policy-device",a.policy_device])
        if not m.startswith("expert"):
            for x in checkpoints:cmd.extend(["--checkpoint",x])
            cmd.extend(["--calibration",a.calibration,"--samples",str(a.samples),"--flow-steps",str(a.flow_steps),"--policy-device",a.policy_device])
        print(f"Running {m}: {' '.join(cmd)}",flush=True)
        subprocess.run(cmd,check=True)
        report=json.loads(path.read_text())
        if (report.get("requested_episodes")!=a.episodes or len(report.get("episodes",[]))!=a.episodes
                or any(r.get("outcome") not in ("success","collision","timeout") for r in report["episodes"])
                or report.get("mode")!=m or report.get("manifest",{}).get("version")!="dynamic-traffic-v2-velocity"
                or report["manifest"].get("physics_device")!=a.physics_device):
            raise RuntimeError(f"Incomplete or incompatible report: {path}")
        paths.append(str(path))
        (out/"completed_reports.json").write_text(json.dumps(paths,indent=2))
    subprocess.run([sys.executable,"-m","scripts.compare_traffic","--reports",*paths,"--output",str(out/"benchmark.json")],check=True)
if __name__=="__main__":main()
