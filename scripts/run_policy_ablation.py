"""Reproducible matched BC architecture matrix; no additional demonstrations."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
MATRIX={"state_det":("state","deterministic"),"cnn_det":("cnn","deterministic"),
        "dino_det":("dinov2","deterministic"),"cnn_cvae":("cnn","cvae"),
        "dino_cvae":("dinov2","cvae"),"cnn_flow":("cnn","flow"),"dino_flow":("dinov2","flow")}
def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):h.update(chunk)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--stage",choices=["train","eval","both"],default="both")
    p.add_argument("--data",default="data/expert_diverse_v3_full.h5");p.add_argument("--output-dir",required=True)
    p.add_argument("--models",nargs="+",choices=list(MATRIX),default=list(MATRIX))
    p.add_argument("--train-seeds",nargs="+",type=int,default=[42]);p.add_argument("--split-seed",type=int,default=42)
    p.add_argument("--horizon",type=int,default=10);p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--samples-per-epoch",type=int,default=5000);p.add_argument("--batch",type=int,default=8)
    p.add_argument("--eval-seed",type=int,default=53000);p.add_argument("--episodes",type=int,default=20)
    p.add_argument("--max-steps",type=int,default=1200);p.add_argument("--action-samples",type=int,default=1)
    p.add_argument("--device",default="cuda:0");p.add_argument("--config",default="configs/collection_v3.yaml")
    p.add_argument("--resume",action="store_true",help="Skip completed runs from the same experiment plan",)

    a=p.parse_args()
    if min(a.horizon,a.epochs,a.samples_per_epoch,a.batch,a.episodes,a.max_steps,a.action_samples)<1:p.error("Invalid budget")
    if len(set(a.models))!=len(a.models) or len(set(a.train_seeds))!=len(a.train_seeds):p.error("No duplicate models or seeds")
    out=Path(a.output_dir);plan=out/"training_plan.json"
    spec=dict(data=a.data,data_sha256=digest(a.data),models=a.models,train_seeds=a.train_seeds,split_seed=a.split_seed,
              horizon=a.horizon,epochs=a.epochs,samples_per_epoch=a.samples_per_epoch,batch=a.batch,sampling="uniform")
    if a.stage in ("train","both"):
        if a.resume and plan.exists():
            if json.loads(plan.read_text())!=spec:raise ValueError("Training plan mismatch")
        else:
            out.mkdir(parents=True,exist_ok=False)
            plan.write_text(json.dumps(spec,indent=2))
        for seed in a.train_seeds:
            for model in a.models:
                backbone,head=MATRIX[model];ck=out/f"{model}_s{seed}.pt"
                metrics=ck.with_suffix(".metrics.json")
                if ck.exists() or metrics.exists():
                    if a.resume and ck.is_file() and metrics.is_file() and len(json.loads(metrics.read_text())["history"])==a.epochs:
                        print("Skipping completed",ck,flush=True);continue
                    raise RuntimeError(f"Partial/previous training artifacts, preserve or move them before restarting: {ck}")
                cmd=[sys.executable,"-u","-m","scripts.train_bc","--data",a.data,"--backbone",backbone,"--head",head,
                     "--horizon",str(a.horizon),"--epochs",str(a.epochs),"--samples-per-epoch",str(a.samples_per_epoch),
                     "--batch",str(a.batch),"--seed",str(seed),"--split-seed",str(a.split_seed),"--sampling","uniform","--output",str(ck)]
                print("Training",cmd,flush=True);subprocess.run(cmd,check=True)
                m=json.loads(ck.with_suffix(".metrics.json").read_text())
                if not ck.is_file() or len(m["history"])!=a.epochs:raise RuntimeError(f"Incomplete training: {ck}")
    if a.stage in ("eval","both"):
        if json.loads(plan.read_text())!=spec:raise ValueError("Training plan mismatch; use same matrix/training arguments")
        eval_dir=out/f"eval_{a.eval_seed}_n{a.episodes}_samples{a.action_samples}";eval_dir.mkdir(exist_ok=a.resume)
        eval_spec=dict(eval_seed=a.eval_seed,episodes=a.episodes,max_steps=a.max_steps,action_samples=a.action_samples,config=a.config,config_sha256=digest(a.config),device=a.device)
        ep=eval_dir/"eval_plan.json"
        if ep.exists() and json.loads(ep.read_text())!=eval_spec:raise ValueError("Evaluation plan mismatch")
        ep.write_text(json.dumps(eval_spec,indent=2))
        for seed in a.train_seeds:
            paths=[]
            for model in a.models:
                ck=out/f"{model}_s{seed}.pt"
                if not ck.is_file():raise FileNotFoundError(ck)
                path=eval_dir/f"{model}_s{seed}.json"
                if path.exists():
                    report=json.loads(path.read_text())
                    if a.resume and len(report["episodes"])==a.episodes and all(r["outcome"]!="interrupted" for r in report["episodes"]):
                        print("Skipping completed",path,flush=True);paths.append(str(path));continue
                    raise RuntimeError(f"Partial/previous evaluation, preserve or move before restart: {path}")
                cmd=[sys.executable,"-u","-m","scripts.evaluate_diverse","--headless","--device",a.device,
                     "--policy","bc","--checkpoint",str(ck),"--config",a.config,"--episodes",str(a.episodes),
                     "--seed",str(a.eval_seed),"--max-steps",str(a.max_steps),"--action-samples",str(a.action_samples),"--output",str(path)]
                print("Evaluating",cmd,flush=True);subprocess.run(cmd,check=True)
                report=json.loads(path.read_text())
                if len(report["episodes"])!=a.episodes or any(r["outcome"]=="interrupted" for r in report["episodes"]):raise RuntimeError("Incomplete rollout")
                paths.append(str(path))
            if len(paths)>1:
                subprocess.run([sys.executable,"-m","scripts.compare_navigation","--reports",*paths,"--output",str(eval_dir/f"comparison_s{seed}.json")],check=True)
if __name__=="__main__":main()
