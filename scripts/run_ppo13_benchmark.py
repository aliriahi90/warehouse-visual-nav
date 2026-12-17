"""Paired PPO actor-initialization study with fixed-step held-out curves."""
import argparse
from pathlib import Path
import subprocess
import sys
from warehouse_nav.rl.ppo13_common import VERSION,MODES,checkpoint_steps,validate_disjoint,sha256,read_json,atomic_json


def plan_file(path,spec,resume):
    if path.exists():
        if not resume or read_json(path)!=spec:raise ValueError(f"Existing or mismatched plan {path}; use identical args with --resume or choose a new directory")
    else:
        if path.parent.exists() and any(path.parent.iterdir()):raise ValueError(f"Nonempty directory without plan: {path.parent}")
        path.parent.mkdir(parents=True,exist_ok=True);atomic_json(path,spec)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoder",required=True);p.add_argument("--actor-dir",required=True);p.add_argument("--output-dir",required=True)
    p.add_argument("--stage",choices=["train","eval","both"],default="both");p.add_argument("--resume",action="store_true")
    p.add_argument("--train-seeds",type=int,nargs="+",default=[42]);p.add_argument("--steps",type=int,default=8192)
    p.add_argument("--checkpoint-every",type=int,default=2048);p.add_argument("--n-steps",type=int,default=256);p.add_argument("--batch",type=int,default=64)
    p.add_argument("--scenario-seed",type=int,default=58000);p.add_argument("--scenario-count",type=int,default=100)
    p.add_argument("--eval-seed",type=int,default=59000);p.add_argument("--episodes",type=int,default=10)
    p.add_argument("--max-steps",type=int,default=1200);p.add_argument("--scale",type=float,default=.2)
    p.add_argument("--config",default="configs/collection_v3.yaml");p.add_argument("--device",default="cuda:0")
    p.add_argument("--eval-layout",choices=["default","wide","offset"],default="default")
    p.add_argument("--eval-lighting",choices=["normal","dim","bright"],default="normal")
    p.add_argument("--eval-clutter",choices=["none","mapped","unmapped"],default="none")
    p.add_argument("--eval-clutter-pattern",choices=["a","b"],default="a")
    p.add_argument("--eval-challenge-only",action="store_true")
    a=p.parse_args(argv)
    targets=checkpoint_steps(a.steps,a.checkpoint_every,a.n_steps)
    validate_disjoint(a.scenario_seed,a.scenario_count,a.eval_seed,a.episodes)
    if min(a.batch,a.max_steps)<1 or a.batch<2 or a.n_steps%a.batch or not 0<a.scale<=1 or len(set(a.train_seeds))!=len(a.train_seeds):
        p.error("Invalid PPO budget")
    if a.eval_challenge_only and a.eval_clutter!="unmapped":p.error("Challenge requires unmapped clutter")
    out=Path(a.output_dir);actors={s:Path(a.actor_dir)/f"actor_s{s}.pt" for s in a.train_seeds}
    encoder_hash=sha256(a.encoder);actor_hashes={str(s):sha256(path) for s,path in actors.items()}
    spec=dict(version=VERSION,encoder_sha256=encoder_hash,actor_hashes=actor_hashes,steps=a.steps,targets=targets,
        train_seeds=a.train_seeds,n_steps=a.n_steps,batch=a.batch,scenario_seed=a.scenario_seed,scenario_count=a.scenario_count,
        max_steps=a.max_steps,scale=a.scale,config_sha256=sha256(a.config),device=a.device,modes=list(MODES))
    plan=out/"benchmark_plan.json"
    if a.stage in ("train","both"):plan_file(plan,spec,a.resume)
    elif read_json(plan)!=spec:raise ValueError("Use original training arguments for evaluation")
    jobs={}
    for seed,actor in actors.items():
        for mode in MODES:
            job=out/f"{mode}_s{seed}";done=job/"complete.json"
            def complete():
                if not done.is_file():return False
                r=read_json(done)
                if r.get("actual_steps")!=a.steps or [x["step"] for x in r["records"]]!=targets:return False
                for t,row in zip(targets,r["records"]):
                    path=job/f"step_{t:08d}.zip";m=read_json(path.with_suffix(".meta.json"))
                    if (not path.is_file() or sha256(path)!=row["sha256"] or m["checkpoint_sha256"]!=row["sha256"] or
                        m["actual_steps"]!=t or m["seed"]!=seed or m["mode"]!=mode or m["encoder_sha256"]!=encoder_hash or
                        m["actor_init_sha256"]!=actor_hashes[str(seed)] or m["scenario_seed"]!=a.scenario_seed or
                        m["scenario_count"]!=a.scenario_count or m["config_sha256"]!=spec["config_sha256"] or
                        m["max_steps"]!=a.max_steps or m["scale"]!=a.scale or m["n_steps"]!=a.n_steps or m["batch"]!=a.batch):
                        return False
                return True
            if a.stage in ("train","both"):
                if job.exists():
                    if not a.resume or not complete():raise RuntimeError(f"Partial/existing PPO job: {job}; preserve or move directory before rerun")
                    print("Skipping completed",job,flush=True)
                else:
                    cmd=[sys.executable,"-u","-m","scripts.train_ppo13","--headless","--device",a.device,
                        "--encoder",a.encoder,"--actor-init",str(actor),"--mode",mode,"--output-dir",str(job),
                        "--steps",str(a.steps),"--checkpoint-every",str(a.checkpoint_every),"--n-steps",str(a.n_steps),
                        "--batch",str(a.batch),"--seed",str(seed),"--scenario-seed",str(a.scenario_seed),
                        "--scenario-count",str(a.scenario_count),"--max-steps",str(a.max_steps),"--scale",str(a.scale),"--config",a.config]
                    print("Training",cmd,flush=True);subprocess.run(cmd,check=True)
            if not complete():raise RuntimeError(f"Incomplete PPO job: {job}")
            jobs[(seed,mode)]=job
    first=None
    for job in jobs.values():
        m=read_json(job/"training_plan.json")
        common={k:m[k] for k in ("scenario_pool","scene","config_sha256","clearance_weight","smoothness_weight","learning_rate","gamma","gae_lambda","arch","log_std_init","n_epochs")}
        if first is None:first=common
        elif first!=common:raise ValueError("Unmatched training fixtures or PPO hyperparameters")
    if a.stage=="train":return
    scene=f"{a.eval_layout}_{a.eval_lighting}_{a.eval_clutter}_{a.eval_clutter_pattern}"+("_challenge" if a.eval_challenge_only else "")
    eval_dir=out/f"eval_{a.eval_seed}_n{a.episodes}_{scene}"
    check_hashes={f"{s}_{m}_{t}":sha256(job/f"step_{t:08d}.zip") for (s,m),job in jobs.items() for t in targets}
    eval_spec=dict(seed=a.eval_seed,episodes=a.episodes,scene=scene,device=a.device,max_steps=a.max_steps,checkpoint_hashes=check_hashes)
    plan_file(eval_dir/"eval_plan.json",eval_spec,a.resume)
    for seed,actor in actors.items():
        for t in targets:
            for mode in MODES:
                # Zero-step residual = zero-step warm deterministic BC.
                if t==0 and mode=="residual":continue
                ck=jobs[(seed,mode)]/f"step_{t:08d}.zip";report=eval_dir/f"{mode}_s{seed}_t{t:08d}.json"
                settings=dict(mode=mode,actual_steps=t,train_seed=seed,checkpoint_sha256=check_hashes[f"{seed}_{mode}_{t}"],
                    encoder_sha256=encoder_hash,actor_init_sha256=actor_hashes[str(seed)])
                def complete_report():
                    if not report.is_file():return False
                    r=read_json(report);rows=r["episodes"]
                    return (r.get("policy_settings")==settings and r["requested_episodes"]==a.episodes and
                        [row["seed"] for row in rows]==list(range(a.eval_seed,a.eval_seed+a.episodes)) and
                        all(row["outcome"] in ("success","collision","timeout","stagnation") for row in rows))
                if report.exists():
                    if not a.resume or not complete_report():raise RuntimeError(f"Previous/partial evaluation {report}")
                    print("Skipping completed",report,flush=True)
                else:
                    cmd=[sys.executable,"-u","-m","scripts.evaluate_diverse","--headless","--device",a.device,"--policy","ppo13",
                        "--checkpoint",a.encoder,"--actor-init",str(actor),"--ppo-checkpoint",str(ck),"--config",a.config,
                        "--episodes",str(a.episodes),"--seed",str(a.eval_seed),"--max-steps",str(a.max_steps),
                        "--layout",a.eval_layout,"--lighting",a.eval_lighting,"--clutter",a.eval_clutter,
                        "--clutter-pattern",a.eval_clutter_pattern,"--output",str(report)]
                    if a.eval_challenge_only:cmd.append("--challenge-only")
                    print("Evaluating",cmd,flush=True);subprocess.run(cmd,check=True)
                if not complete_report():raise RuntimeError(f"Incomplete evaluation {report}")
    subprocess.run([sys.executable,"-m","scripts.summarize_ppo13","--reports-dir",str(eval_dir)],check=True)
    print("Completed:",eval_dir,flush=True)

if __name__=="__main__":main()
