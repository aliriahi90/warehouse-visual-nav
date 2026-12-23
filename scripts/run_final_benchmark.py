"""Phase 15: fixed, paired, resumable confirmation suites.

Run from the repository root; no Isaac imports in the orchestration process.
Only complete and validated reports are accepted. No tuning on final fixtures.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

from scripts.compare_navigation import compare, same_scenarios, validate
from scripts.compare_traffic import compare_traffic, metrics as traffic_metrics
from scripts.run_policy_ablation import digest
from warehouse_nav.rl.ppo13_common import atomic_json, read_json, VERSION
from scripts.summarize_ppo13 import analyze

SEEDS = (42, 43, 44)
CORE = ("cnn_det", "dino_det", "cnn_flow", "dino_flow")
EXTRA = ("state_det", "cnn_cvae", "dino_cvae")
STEPS = (0, 2048, 4096, 6144, 8192)
MODES = ("scratch", "warm", "residual")
TRAFFIC = ("raw", "yielding", "oracle-rgbd-yielding",
           "estimated-yielding", "estimated-hybrid-yielding",
           "expert-estimated-yielding")
GROUPS = {
    "architecture": (60000, 20, {}),
    "architecture-shift": (61000, 20, {"layout": "offset", "lighting": "dim"}),
    "temporal": (62000, 20, {}),
    "ppo-curve": (63000, 20, {}),
    "ppo-shift": (64000, 20, {"layout": "offset", "lighting": "dim"}),
    "clutter": (65000, 20, {"clutter": "unmapped", "clutter-pattern": "b", "challenge-only": True}),
    "traffic": (66000, 24, {"actor-color": "red", "lighting": "normal"}),
    "traffic-shift": (67000, 24, {"actor-color": "purple", "lighting": "dim"}),
}
DEFAULT_SCENE = {"layout": "default", "lighting": "normal", "clutter": "none", "clutter-pattern": "a"}


def command(module, options):
    cmd = ["-u", "-m", "scripts."+module]
    for k, v in options.items():
        if v is True:
            cmd.append("--"+k)
        elif v is not False and v is not None:
            cmd.extend(["--"+k, str(v)])
    return cmd


def cases(a):
    group = a.group
    traffic = group.startswith("traffic")
    seed, n, scene = GROUPS[group]
    seeds = (42,) if a.smoke else SEEDS
    if a.smoke:
        seed = 59600 + list(GROUPS).index(group)*10
        n = 1 if not traffic else 3
    common = {"headless": True, "device": a.device, "seed": seed,
              "episodes": n, "max-steps": 900 if traffic else 1200, **scene}
    if not traffic:
        common = {**DEFAULT_SCENE, **common, "config": a.config}
    jobs = []

    def add(name, method, train_seed, opts, artifacts=(), **tags):
        jobs.append(dict(id=name, method=method, train_seed=train_seed,
                         args={**common, **opts}, artifacts=[str(p) for p in artifacts], **tags))

    def expert():
        add("expert_v3", "expert_v3", None, {"policy": "expert_v3"})

    def bc(model, s, path, k=1, label=None, hist=None):
        method = label or model
        add(f"{method}_s{s}", method, s, {"policy": "bc", "checkpoint": str(path), "execute-steps": k},
            [path, path.with_suffix(".metrics.json"), path.parent/"training_plan.json"], expected_history=hist)

    if group.startswith("architecture") or group == "clutter":
        expert()
        for s in seeds:
            parent = Path(a.arch_dir if s == 42 else a.arch_replica_dir)
            models = (CORE if group == "architecture" else ("cnn_flow", "dino_flow"))
            if a.smoke:
                models = ("cnn_flow",)
            elif group == "architecture" and s == 42:
                models += EXTRA
            for model in models:
                bc(model, s, parent/f"{model}_s{s}.pt", hist=1)
    elif group == "temporal":
        parent = Path(a.temporal_dir)
        for variant, k in (("single", 1), ("repeat", 1), ("past", 1), ("past", 3), ("past", 5)):
            if a.smoke and (variant, k) not in (("past", 1), ("past", 5)):
                continue
            bc(variant, 42, parent/f"{variant}_s42.pt", k, f"{variant}_k{k}", 1 if variant == "single" else 4)
    elif group.startswith("ppo"):
        if group == "ppo-shift":
            expert()
        for s in seeds:
            actor = Path(a.actor_dir)/f"actor_s{s}.pt"
            parent = Path(a.ppo_dir if s == 42 else a.ppo_replica_dir)
            for mode in MODES:
                for t in (STEPS if group == "ppo-curve" else (0, STEPS[-1])):
                    if t == 0 and (mode == "residual" or (group == "ppo-shift" and mode == "scratch")):
                        continue
                    if a.smoke and (mode, t) not in (("warm", 0), ("warm", 8192)):
                        continue
                    ck = parent/f"{mode}_s{s}"/f"step_{t:08d}.zip"
                    add(f"{mode}_s{s}_t{t:08d}", f"{mode}_t{t:08d}", s,
                        {"policy": "ppo13", "checkpoint": a.encoder, "actor-init": str(actor),
                         "ppo-checkpoint": str(ck)}, [a.encoder, actor, ck, ck.with_suffix(".meta.json")],
                        ppo_mode=mode, ppo_step=t)
    else:
        for mode in TRAFFIC:
            if a.smoke and mode not in ("raw", "estimated-yielding"):
                continue
            learned = not mode.startswith("expert")
            # Pass the identical detector identity to ALL modes, including raw/oracle.
            opts = {"mode": mode, "policy-device": a.device, "samples": 6, "flow-steps": 8,
                    "detector-checkpoint": a.detector}
            artifacts = [a.detector]
            if learned:
                opts.update(checkpoint=a.traffic_ck, calibration=a.calibration)
                artifacts.extend([a.traffic_ck, a.calibration])
            add(mode, mode, 42 if learned else None, opts, artifacts)
    return jobs


def file_hashes(paths):
    result = {}
    for p in sorted(set(map(str, paths))):
        if not Path(p).is_file():
            raise FileNotFoundError(f"Required artifact missing: {p}. Complete the relevant training stage before locking this suite.")
        result[p] = digest(p)
    return result


def source_hashes():
    return file_hashes(str(p) for folder in ("scripts", "warehouse_nav") for p in Path(folder).rglob("*.py"))


def validate_inputs(jobs, hashes):
    ppo_common = None
    bc_metadata = None
    bc_data_sha = None
    for job in jobs:
        a = job["args"]
        if a.get("policy") == "bc":
            m = read_json(Path(a["checkpoint"]).with_suffix(".metrics.json"))
            st = m["metadata"]
            if st["seed"] != job["train_seed"] or st["split_seed"] != 42 or st["sampling"] != "uniform":
                raise ValueError(f"BC training metadata mismatch: {job['id']}")
            if st.get("history", 1) != job["expected_history"] or len(m["history"]) != 10:
                raise ValueError(f"BC history/epoch mismatch: {job['id']}")
            temporal = job["method"].startswith(("past_", "repeat_", "single_"))
            training = read_json(Path(a["checkpoint"]).parent/"training_plan.json")
            wanted = {"split_seed": 42, "horizon": 10, "epochs": 10, "sampling": "uniform",
                      "samples_per_epoch": 3000 if temporal else 5000, "batch": 2 if temporal else 8}
            if any(training.get(k) != v for k,v in wanted.items()) or job["train_seed"] not in training["train_seeds"]:
                raise ValueError("Training plan budget mismatch")
            if bc_data_sha is None:
                bc_data_sha = training["data_sha256"]
            elif bc_data_sha != training["data_sha256"]:
                raise ValueError("BC demonstration dataset identity differs")
            if st["samples_per_epoch"] != (3000 if temporal else 5000):
                raise ValueError(f"BC budget mismatch: {job['id']}")
            scene_split = (st["train_episodes"], st["val_episodes"])
            if bc_metadata is None:
                bc_metadata = scene_split
            elif bc_metadata != scene_split:
                raise ValueError("BC episode splits differ")
        elif a.get("policy") == "ppo13":
            m = read_json(Path(a["ppo-checkpoint"]).with_suffix(".meta.json"))
            expected = {"version": VERSION, "mode": job["ppo_mode"], "actual_steps": job["ppo_step"],
                        "seed": job["train_seed"], "steps": 8192, "n_steps": 256, "batch": 64,
                        "scenario_seed": 58000, "scenario_count": 100, "scale": .2, "max_steps": 1200,
                        "checkpoint_sha256": hashes[a["ppo-checkpoint"]], "encoder_sha256": hashes[a["checkpoint"]],
                        "actor_init_sha256": hashes[a["actor-init"]], "config_sha256": hashes[a["config"]]}
            if any(m.get(k) != v for k, v in expected.items()):
                raise ValueError(f"PPO checkpoint metadata mismatch: {job['id']}")
            common = {k: m[k] for k in ("scenario_pool", "scene", "clearance_weight", "smoothness_weight",
                      "learning_rate", "gamma", "gae_lambda", "arch", "log_std_init", "n_epochs")}
            if ppo_common is None:
                ppo_common = common
            elif common != ppo_common:
                raise ValueError("PPO training scenarios/hyperparameters differ")
        elif a.get("calibration"):
            cal = read_json(a["calibration"])
            pred = cal["predictor"]
            if pred["checkpoint_sha256"] != [hashes[a["checkpoint"]]] or pred["samples"] != 6 or pred["flow_steps"] != 8:
                raise ValueError("Traffic calibration checkpoint/sample mismatch")


def verify_report(report, job, hashes):
    a = job["args"]
    rows = validate(report)
    want = list(range(a["seed"], a["seed"]+a["episodes"]))
    if list(rows) != want or report["requested_episodes"] != a["episodes"]:
        raise ValueError(f"Scenario coverage mismatch: {job['id']}")
    manifest = report["manifest"]
    for key in ("seed", "episodes", "max_steps"):
        if manifest[key] != a[key.replace("_", "-")]:
            raise ValueError(f"Manifest mismatch: {key}")
    import hashlib
    if report["scenario_hash"] != hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest():
        raise ValueError("Invalid scenario manifest hash")
    scene = manifest.get("scene", DEFAULT_SCENE)
    for key in DEFAULT_SCENE:
        if scene.get(key.replace("-", "_"), DEFAULT_SCENE.get(key)) != a.get(key, DEFAULT_SCENE[key]):
            raise ValueError(f"Unexpected scene: {key}")
    if bool(manifest.get("challenge_only", False)) != bool(a.get("challenge-only", False)):
        raise ValueError("Challenge flag mismatch")
    for row in rows.values():
        if not 0 < row["steps"] <= a["max-steps"] or len(row["commands"]) != row["steps"] or len(row["trajectory"]) != row["steps"]+1:
            raise ValueError("Incomplete motion trace")
        if not math.isclose(row["sim_seconds"], row["steps"]*.1, abs_tol=1e-5):
            raise ValueError("Incorrect simulated duration")
    if "mode" in a:
        if report["policy"] != "dynamic-traffic" or report["mode"] != a["mode"] or manifest["physics_device"] != a["device"]:
            raise ValueError("Traffic mode/device mismatch")
        if manifest.get("actor_color", "red") != a["actor-color"]:
            raise ValueError("Traffic actor color mismatch")
        st = report["settings"]
        if st.get("detector_checkpoint_sha256") != hashes[a["detector-checkpoint"]]:
            raise ValueError("Detector mismatch")
        if "estimated" in a["mode"] and not all("rgbd_control" in r for r in rows.values()):
            raise ValueError("Missing estimated-control trace")
        if a.get("checkpoint"):
            gate = st["gate"]
            if gate["calibration_sha256"] != hashes[a["calibration"]] or gate["predictor"]["checkpoint_sha256"] != [hashes[a["checkpoint"]]]:
                raise ValueError("Traffic predictor mismatch")
            if gate["predictor"]["samples"] != 6 or gate["predictor"]["flow_steps"] != 8 or gate["policy_device"] != a["policy-device"]:
                raise ValueError("Traffic sample/flow/device mismatch")
        elif st["gate"] is not None:
            raise ValueError("Expert baseline has learned gate")
        traffic_metrics(report)
    else:
        if report["policy"] != a["policy"] or report["sensor_mode"] != "full" or report["action_samples"] != 1:
            raise ValueError("Unexpected navigation policy settings")
        st = report["policy_settings"]
        if a["policy"] == "bc":
            if st["checkpoint_sha256"] != hashes[a["checkpoint"]] or st["execute_steps"] != a["execute-steps"] or st["history"] != job["expected_history"] or st["prediction_horizon"] != 10:
                raise ValueError("BC artifact/architecture mismatch")
            if job["method"].startswith(("past_", "repeat_", "single_")):
                mode = "repeat" if job["method"].startswith("repeat_") else "past"
                if st["history_mode"] != mode or st["history_stride"] != (1 if job["expected_history"] == 1 else 2):
                    raise ValueError("Temporal history mismatch")
        elif a["policy"] == "ppo13":
            expected = {"mode": job["ppo_mode"], "actual_steps": job["ppo_step"], "train_seed": job["train_seed"],
                        "checkpoint_sha256": hashes[a["ppo-checkpoint"]], "encoder_sha256": hashes[a["checkpoint"]],
                        "actor_init_sha256": hashes[a["actor-init"]]}
            if st != expected:
                raise ValueError("PPO report/checkpoint mismatch")
    return rows


def summarize(out, plan, reports):
    jobs = plan["jobs"]
    # Compare every method against the same fixtures before any statistics.
    entries = [(j["id"], reports[j["id"]]) for j in jobs]
    result = compare_traffic(entries) if plan["group"].startswith("traffic") else compare(entries)
    runs = result["runs"]
    table = []
    for j in jobs:
        r = runs[j["id"]]
        row = {"method": j["method"], "train_seed": j["train_seed"], "episodes": r["n"],
               "success": r["success_rate"], "collision": r["collision_rate"],
               "timeout": r["counts"].get("timeout", 0)/r["n"],
               "stagnation": r["counts"].get("stagnation", 0)/r["n"],
               "planned_path_score": r["planned_path_success_score"],
               "success_time_s": r["mean_success_time_s"],
               "median_episode_p95_ms": r["median_episode_p95_inference_ms"],
               "mean_final_distance_m": r["mean_final_distance_m"],
               "median_min_static_scan_m": statistics.median(x["min_static_scan_m"] for x in reports[j["id"]]["episodes"])}
        row.update(r.get("traffic", {}))
        table.append(row)
    aggregate = []
    metrics = ("success", "collision", "timeout", "planned_path_score", "success_time_s",
               "median_episode_p95_ms", "median_min_static_scan_m")
    for method in sorted({j["method"] for j in jobs}):
        subset = [r for r in table if r["method"] == method]
        row = {"method": method, "training_seeds": [r["train_seed"] for r in subset if r["train_seed"] is not None],
               "runs": len(subset), "fixtures_per_run": subset[0]["episodes"]}
        for key in metrics:
            values = [r[key] for r in subset if r[key] is not None]
            row[key+"_mean"] = statistics.mean(values) if values else None
            row[key+"_sd"] = statistics.stdev(values) if len(values)>1 else None
            row[key+"_available_runs"] = len(values)
        aggregate.append(row)
    # Paired effects across matched seeds; compare architecture using explicit
    # contrasts, not just every policy vs the classical oracle.
    contrasts = []
    choices = [("cnn_flow", "cnn_det"), ("dino_flow", "dino_det"),
               ("dino_flow", "cnn_flow"), ("dino_det", "cnn_det"),
               ("past_k1", "repeat_k1"), ("past_k1", "single_k1"),
               ("past_k5", "past_k1"), ("warm_t00008192", "scratch_t00008192"),
               ("warm_t00008192", "warm_t00000000"), ("residual_t00008192", "warm_t00000000"),
               ("estimated-yielding", "raw"), ("estimated-yielding", "oracle-rgbd-yielding"),
               ("estimated-hybrid-yielding", "estimated-yielding"), ("estimated-yielding", "expert-estimated-yielding")]
    by = {(j["method"], j["train_seed"]): reports[j["id"]] for j in jobs}
    for treatment, baseline in choices:
        matched = sorted({s for m,s in by if m==treatment} & {s for m,s in by if m==baseline}, key=str)
        effects = []
        if not matched and (baseline,None) in by:
            matched = sorted((s for m,s in by if m==treatment), key=str)
        for s in matched:
            r1, r0 = by[treatment,s], by.get((baseline,s),by.get((baseline,None)))
            pair = compare([("baseline", r0), ("treatment", r1)])
            delta = dict(pair["paired_vs_baseline"]["treatment"])
            a,b = validate(r1),validate(r0)
            common = [k for k in a if a[k]["outcome"]==b[k]["outcome"]=="success"]
            delta.update(train_seed=s, joint_successes=len(common),
                         paired_success_time_difference_s=statistics.mean(a[k]["sim_seconds"]-b[k]["sim_seconds"] for k in common) if common else None)
            effects.append(delta)
        if effects:
            ds = [e["success_rate_difference"] for e in effects]
            contrasts.append(dict(treatment=treatment,baseline=baseline,per_seed=effects,
                                  mean_success_difference=statistics.mean(ds),sd_success_difference=statistics.stdev(ds) if len(ds)>1 else None))
    result.update(per_run=table, aggregate=aggregate, contrasts=contrasts,
                  notes=["Training seeds, not seed-by-episode pairs, are the replicate unit for across-training variation.",
                         "Wilson intervals and McNemar p-values are per trained policy, descriptive and unadjusted; do not pool shared fixtures as independent.",
                         "Success-time metrics condition on success; compare paired joint successes as well.",
                         "Planned-path score uses nominal planned path, not verified geodesic SPL.",
                         "Traffic estimate controller is not integrated PPO; classical map and ego pose remain privileged."])
    atomic_json(out/"summary.json", result)
    for name, rows in (("per_run.csv", table), ("aggregate.csv", aggregate)):
        with (out/name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader();writer.writerows(rows)
    if plan["group"] == "ppo-curve" and not plan["smoke"]:
        atomic_json(out/"learning_curves.json", analyze(list(reports.values())))
        subprocess.run([sys.executable, "-m", "scripts.summarize_ppo13", "--reports-dir", str(out)], check=True)


def run(a):
    jobs = cases(a)
    group = a.group
    out = Path(a.output_dir) / group
    if a.smoke and "smoke" not in Path(a.output_dir).name:
        raise ValueError("Use a separate output directory with 'smoke' in its name")
    if not a.smoke and not a.confirm_final and not a.dry_run:
        raise ValueError("Review development results and freeze settings before running final suites; pass --confirm-final.")
    files = [p for j in jobs for p in j["artifacts"]]
    if not group.startswith("traffic"):
        files.append(a.config)
    hashes = file_hashes(files)
    validate_inputs(jobs, hashes)
    plan = dict(version="phase15-v1", group=group, smoke=a.smoke, jobs=jobs, hashes=hashes, sources=source_hashes())
    if a.dry_run:
        print(f"{len(jobs)} runs, {sum(j['args']['episodes'] for j in jobs)} episodes. All required artifacts verified.")
        for j in jobs:print(j["id"], j["args"])
        return
    plan_path = out/"plan.json"
    if plan_path.exists():
        if not a.resume or read_json(plan_path) != plan:
            raise ValueError("Existing or changed plan; do not overwrite final results. Use identical args with --resume.")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("Existing files without plan")
        out.mkdir(parents=True, exist_ok=True)
        atomic_json(plan_path, plan)
    if a.lock_only:
        print(f"Locked {len(jobs)} evaluations at {plan_path}; use --resume to execute.", flush=True)
        return
    if group.startswith("traffic"):
        preflight = out/"preflight.json"
        if not preflight.exists():
            subprocess.run([sys.executable, *command("test_traffic", {"headless":True,"device":a.device,"output":str(preflight)})], check=True)
        r = read_json(preflight)
        if not r["passed"] or r["physics_device"] != a.device or r["actor_model"] != "dynamic-bounded-velocity-v2":
            raise RuntimeError("Traffic preflight failed. Do not use this suite.")
    reports = {}
    first = None
    for i,j in enumerate(jobs,1):
        report = out/(j["id"]+".json")
        if report.exists():
            print(f"[{i}/{len(jobs)}] Checking existing {report}", flush=True)
            if not a.resume:raise FileExistsError(report)
        else:
            print(f"[{i}/{len(jobs)}] Running {j['id']}", flush=True)
            opts = {**j["args"], "output": str(report)}
            subprocess.run([sys.executable,*command("evaluate_traffic" if group.startswith("traffic") else "evaluate_diverse",opts)],check=True)
        try:
            r = read_json(report)
            rows = verify_report(r,j,hashes)
            if first is None:first = r
            else:
                same_scenarios(validate(first),rows)
                if r["scenario_hash"] != first["scenario_hash"]:
                    raise ValueError("Fixture manifest differs")
            reports[j["id"]] = r
        except Exception as exc:
            raise RuntimeError(f"Invalid/partial report {report}; preserve it for diagnosis; do not include it in paper. {exc}") from exc
    if hashes != file_hashes(files) or plan["sources"] != source_hashes():
        raise RuntimeError("Inputs/source changed during execution")
    summarize(out,plan,reports)
    derived = ["summary.json", "per_run.csv", "aggregate.csv", "learning_curves.json", "learning_curves.png", "preflight.json"]
    atomic_json(out/"complete.json", {"reports": {j:digest(out/(j+".json")) for j in reports},
                                    "plan_sha256":digest(plan_path),"summary_sha256":digest(out/"summary.json"),
                                    "derived":{name:digest(out/name) for name in derived if (out/name).is_file()}})
    print(f"Completed {group}: {out}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", required=True, choices=GROUPS)
    p.add_argument("--output-dir", default="runs/phase15_final")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--lock-only", action="store_true", help="Freeze plan without launching Isaac")
    p.add_argument("--confirm-final", action="store_true")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--config", default="configs/collection_v3.yaml")
    p.add_argument("--arch-dir", default="runs/phase11_ablation_dev")
    p.add_argument("--arch-replica-dir", default="runs/phase15_arch_replicates")
    p.add_argument("--temporal-dir", default="runs/phase12_dino_flow_dev")
    p.add_argument("--encoder", default="runs/phase12_dino_flow_dev/past_s42.pt")
    p.add_argument("--actor-dir", default="runs/phase13_actor_dev")
    p.add_argument("--ppo-dir", default="runs/phase13_dev")
    p.add_argument("--ppo-replica-dir", default="runs/phase15_ppo_replicates")
    p.add_argument("--traffic-ck", default="runs/phase11_ablation_dev/cnn_flow_s42.pt")
    p.add_argument("--calibration", default="runs/phase14_cnn_flow_calibration.json")
    p.add_argument("--detector", default="runs/rgbd_detector_pilot.pt")
    a = p.parse_args(argv)
    if a.dry_run and a.lock_only:p.error("Choose dry-run or lock-only")
    run(a)

if __name__ == "__main__":
    main()
