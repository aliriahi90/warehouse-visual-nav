"""Matched history and receding-horizon study; resume only completed jobs."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from scripts.run_policy_ablation import digest

VARIANTS=("single","repeat","past")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)


def checked_plan(path, spec, resume):
    if path.exists():
        if not resume or read(path)!=spec:
            raise ValueError(f"Existing or incompatible plan: {path}; use identical args with --resume or new directory")
    else:
        if path.parent.exists() and any(path.parent.iterdir()):
            raise RuntimeError(f"No plan in nonempty directory: {path.parent}")
        path.parent.mkdir(parents=True,exist_ok=True)
        write(path,spec)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["train","eval","both"],default="both")
    p.add_argument("--data",default="data/expert_diverse_v3_full.h5")
    p.add_argument("--config",default="configs/collection_v3.yaml")
    p.add_argument("--output-dir",required=True);p.add_argument("--resume",action="store_true")
    p.add_argument("--backbone",choices=["cnn","dinov2","state"],default="cnn")
    p.add_argument("--head",choices=["deterministic","cvae","flow"],default="flow")
    p.add_argument("--history",type=int,default=4);p.add_argument("--history-stride",type=int,default=2)
    p.add_argument("--horizon",type=int,default=10);p.add_argument("--execute-steps",type=int,nargs="+",default=[1,3])
    p.add_argument("--train-seeds",type=int,nargs="+",default=[42]);p.add_argument("--split-seed",type=int,default=42)
    p.add_argument("--epochs",type=int,default=3);p.add_argument("--samples-per-epoch",type=int,default=1000)
    p.add_argument("--val-samples",type=int,default=1000);p.add_argument("--batch",type=int,default=4)
    p.add_argument("--episodes",type=int,default=5);p.add_argument("--eval-seed",type=int,default=55000)
    p.add_argument("--max-steps",type=int,default=1200);p.add_argument("--action-samples",type=int,default=1)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--layout",choices=["default","wide","offset"],default="default")
    p.add_argument("--lighting",choices=["normal","dim","bright"],default="normal")
    p.add_argument("--clutter",choices=["none","mapped","unmapped"],default="none")
    p.add_argument("--clutter-pattern",choices=["a","b"],default="a")
    p.add_argument("--challenge-only",action="store_true")
    a=p.parse_args(argv)
    if a.history<2 or min(a.history_stride,a.horizon,a.epochs,a.samples_per_epoch,a.val_samples,a.batch,a.episodes,a.max_steps,a.action_samples)<1:
        p.error("Invalid history or budget")
    if 1 not in a.execute_steps or min(a.execute_steps)<1 or max(a.execute_steps)>a.horizon:
        p.error("Execution steps must include 1 and never exceed prediction horizon")
    if len(set(a.execute_steps))!=len(a.execute_steps) or len(set(a.train_seeds))!=len(a.train_seeds):p.error("No duplicates")
    a.execute_steps=sorted(a.execute_steps)
    if a.challenge_only and a.clutter!="unmapped":p.error("--challenge-only requires unmapped clutter")
    out=Path(a.output_dir)
    training_plan=dict(data=a.data,data_sha256=digest(a.data),backbone=a.backbone,head=a.head,horizon=a.horizon,
        history=a.history,history_stride=a.history_stride,train_seeds=a.train_seeds,split_seed=a.split_seed,
        epochs=a.epochs,samples_per_epoch=a.samples_per_epoch,val_samples=a.val_samples,batch=a.batch,device=a.device,sampling="uniform",variants=list(VARIANTS))
    plan=out/"training_plan.json"
    if a.stage in ("train","both"):
        checked_plan(plan,training_plan,a.resume)
    elif read(plan)!=training_plan:
        raise ValueError("Use the original training arguments for evaluation")
    jobs=[]
    for seed in a.train_seeds:
        for variant in VARIANTS:
            history=1 if variant=="single" else a.history
            stride=1 if variant=="single" else a.history_stride
            mode="repeat" if variant=="repeat" else "past"
            ck=out/f"{variant}_s{seed}.pt";metrics=ck.with_suffix(".metrics.json")
            cfg=dict(backbone=a.backbone,head=a.head,horizon=a.horizon)
            if history>1:cfg.update(history=history,history_stride=stride)
            expected=dict(seed=seed,split_seed=a.split_seed,sampling="uniform",history=history,history_stride=stride,history_mode=mode,samples_per_epoch=a.samples_per_epoch)
            def complete():
                if not ck.is_file() or not metrics.is_file():return False
                m=read(metrics)
                return len(m["history"])==a.epochs and all(m["metadata"].get(k)==v for k,v in expected.items())
            if a.stage in ("train","both"):
                if ck.exists() or metrics.exists():
                    if not a.resume or not complete():
                        raise RuntimeError(f"Previous/partial training files: {ck}; preserve or move them before restarting")
                    print("Skipping completed",ck,flush=True)
                else:
                    cmd=[sys.executable,"-u","-m","scripts.train_bc","--data",a.data,"--backbone",a.backbone,"--head",a.head,
                        "--horizon",str(a.horizon),"--history",str(history),"--history-stride",str(stride),"--history-mode",mode,
                        "--epochs",str(a.epochs),"--samples-per-epoch",str(a.samples_per_epoch),"--val-samples",str(a.val_samples),
                        "--batch",str(a.batch),"--seed",str(seed),"--split-seed",str(a.split_seed),"--device",a.device,
                        "--sampling","uniform","--output",str(ck)]
                    print("Training",cmd,flush=True);subprocess.run(cmd,check=True)
            if not complete():raise RuntimeError(f"Incomplete/mismatched training job: {ck}")
            jobs.append((seed,variant,ck,digest(ck),cfg,mode))
    # Sanity check same episode split, anchor windows, and validation subset size.
    meta=[read(j[2].with_suffix(".metrics.json"))["metadata"] for j in jobs]
    for k in ("train_episodes","val_episodes","train_windows","val_windows","validation_samples"):
        if any(m[k]!=meta[0][k] for m in meta):raise RuntimeError(f"Unmatched dataset metadata: {k}")
    if a.stage=="train":return
    scene=f"{a.layout}_{a.lighting}_{a.clutter}_{a.clutter_pattern}"+("_challenge" if a.challenge_only else "")
    eval_dir=out/f"eval_{a.eval_seed}_n{a.episodes}_{scene}_k{'-'.join(map(str,a.execute_steps))}_samples{a.action_samples}"
    eval_spec=dict(seed=a.eval_seed,episodes=a.episodes,max_steps=a.max_steps,execute_steps=a.execute_steps,action_samples=a.action_samples,
        scene=scene,device=a.device,config=a.config,config_sha256=digest(a.config),checkpoint_sha256={j[2].name:j[3] for j in jobs})
    checked_plan(eval_dir/"eval_plan.json",eval_spec,a.resume)
    for seed in a.train_seeds:
        reports=[]
        for _,variant,ck,sha,cfg,mode in [j for j in jobs if j[0]==seed]:
            # Repeat-current is the parameter-matched no-history control at K=1.
            for k in ([1] if variant=="repeat" else a.execute_steps):
                path=eval_dir/f"{variant}_k{k}_s{seed}.json"
                def report_complete():
                    if not path.is_file():return False
                    r=read(path);rows=r["episodes"];settings=r["policy_settings"]
                    return (r["requested_episodes"]==a.episodes and r["seed"]==a.eval_seed
                        and r["action_samples"]==a.action_samples and len(rows)==a.episodes
                        and [row["seed"] for row in rows]==list(range(a.eval_seed,a.eval_seed+a.episodes))
                        and all(row["outcome"] in ("success","collision","timeout","stagnation") for row in rows)
                        and settings==dict(history=cfg.get("history",1),history_stride=cfg.get("history_stride",1),
                            history_mode=mode,prediction_horizon=a.horizon,execute_steps=k,checkpoint_sha256=sha))
                if path.exists():
                    if not a.resume or not report_complete():raise RuntimeError(f"Previous/partial evaluation: {path}")
                    print("Skipping completed",path,flush=True)
                else:
                    cmd=[sys.executable,"-u","-m","scripts.evaluate_diverse","--headless","--device",a.device,
                        "--policy","bc","--checkpoint",str(ck),"--config",a.config,"--episodes",str(a.episodes),
                        "--seed",str(a.eval_seed),"--max-steps",str(a.max_steps),"--action-samples",str(a.action_samples),
                        "--execute-steps",str(k),"--layout",a.layout,"--lighting",a.lighting,"--clutter",a.clutter,
                        "--clutter-pattern",a.clutter_pattern,"--output",str(path)]
                    if a.challenge_only:cmd.append("--challenge-only")
                    print("Evaluating",cmd,flush=True);subprocess.run(cmd,check=True)
                if not report_complete():raise RuntimeError(f"Incomplete evaluation: {path}")
                reports.append(str(path))
        subprocess.run([sys.executable,"-m","scripts.compare_navigation","--reports",*reports,"--output",str(eval_dir/f"comparison_s{seed}.json")],check=True)
    print(f"Completed temporal ablation: {eval_dir}",flush=True)


if __name__=="__main__":main()
