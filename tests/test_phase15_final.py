import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.run_final_benchmark import cases, verify_report, file_hashes, GROUPS, summarize, validate_inputs

def args(group, smoke=False):
    return argparse.Namespace(group=group, smoke=smoke, device="cuda:0", config="configs/collection_v3.yaml",
        arch_dir="runs/phase11_ablation_dev",arch_replica_dir="runs/phase15_arch_replicates",
        temporal_dir="runs/phase12_dino_flow_dev",actor_dir="runs/phase13_actor_dev",
        encoder="runs/phase12_dino_flow_dev/past_s42.pt",ppo_dir="runs/phase13_dev",
        ppo_replica_dir="runs/phase15_ppo_replicates",traffic_ck="runs/phase11_ablation_dev/cnn_flow_s42.pt",
        calibration="runs/phase14_cnn_flow_calibration.json",detector="runs/rgbd_detector_pilot.pt")

def report_for(j, hashes, outcome="success"):
    a=j["args"]
    manifest=dict(seed=a["seed"],episodes=a["episodes"],max_steps=a["max-steps"])
    rows=[]
    for s in range(a["seed"],a["seed"]+a["episodes"]):
        rows.append(dict(seed=s,scenario="straight_navigation",requested_start=[0,0,0],start=[0,0,0],goal=[1,0],
            outcome=outcome,steps=1,sim_seconds=.1,trajectory=[[0,0,0],[1,0,0]],commands=[[1,0]],
            planned_length=1.,path_length=1.,final_distance=0.,min_static_scan_m=1.,p95_inference_ms=5.))
    st={}
    if a["policy"]=="bc":
        st=dict(checkpoint_sha256=hashes[a["checkpoint"]],execute_steps=a["execute-steps"],history=j["expected_history"],
                prediction_horizon=10,history_mode="past",history_stride=1)
    return dict(policy=a["policy"],requested_episodes=a["episodes"],scenario_hash=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest(),
                manifest=manifest,episodes=rows,action_samples=1,sensor_mode="full",policy_settings=st)

class FinalBenchmarkTest(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(len(cases(args("architecture"))),16)
        self.assertEqual(len(cases(args("ppo-curve"))),42)
        self.assertEqual(len(cases(args("ppo-shift"))),13)
        self.assertEqual(len(cases(args("temporal"))),5)
        for group in GROUPS:
            jobs=cases(args(group));smoke=cases(args(group,True))
            self.assertEqual(len({j["id"] for j in jobs}),len(jobs))
            self.assertGreaterEqual(jobs[0]["args"]["seed"],60000)
            self.assertLess(smoke[0]["args"]["seed"],60000)
    def test_traffic_detector_shared(self):
        jobs=cases(args("traffic"))
        self.assertEqual(len({j["args"]["detector-checkpoint"] for j in jobs}),1)
        self.assertNotIn("checkpoint",jobs[-1]["args"])
    def test_verify_and_invalid(self):
        j=cases(args("architecture",True))[1];hashes={j["args"]["checkpoint"]:"abc"}
        r=report_for(j,hashes)
        self.assertEqual(len(verify_report(r,j,hashes)),1)
        bad_hash={j["args"]["checkpoint"]:"other"}
        with self.assertRaises(ValueError):verify_report(r,j,bad_hash)
        r["episodes"][0]["outcome"]="interrupted"
        with self.assertRaises(ValueError):verify_report(r,j,hashes)
    def test_partial(self):
        j=cases(args("architecture"))[0];r=report_for(j,{})
        r["episodes"].pop()
        with self.assertRaises(ValueError):verify_report(r,j,{})
    def test_summarize(self):
        jobs=cases(args("architecture",True));hashes={jobs[1]["args"]["checkpoint"]:"abc"}
        reports={j["id"]:report_for(j,hashes) for j in jobs}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            summarize(p,{"group":"architecture","smoke":True,"jobs":jobs},reports)
            self.assertEqual(json.loads((p/"summary.json").read_text())["per_run"][0]["success"],1)
            self.assertTrue((p/"per_run.csv").is_file())
    def test_missing_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):file_hashes([str(Path(tmp)/"missing")])


class PackageTest(unittest.TestCase):
    def test_package_and_tamper(self):
        from scripts.package_phase15_results import package
        from scripts.run_final_benchmark import digest
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/"architecture";out.mkdir()
            jobs=cases(args("architecture",True))
            hashes={jobs[1]["args"]["checkpoint"]:"abc"}
            plan=dict(group="architecture",smoke=False,jobs=jobs,hashes=hashes,sources={})
            (out/"plan.json").write_text(json.dumps(plan))
            reports={j["id"]:report_for(j,hashes) for j in jobs}
            for name,report in reports.items():(out/(name+".json")).write_text(json.dumps(report))
            summarize(out,plan,reports)
            done=dict(reports={name:digest(out/(name+".json")) for name in reports},plan_sha256=digest(out/"plan.json"),
                      summary_sha256=digest(out/"summary.json"),derived={name:digest(out/name) for name in ("summary.json","per_run.csv","aggregate.csv")})
            (out/"complete.json").write_text(json.dumps(done))
            with self.assertRaises(RuntimeError):package(root,root/"full.zip")
            package(root,root/"partial.zip",True)
            with zipfile.ZipFile(root/"partial.zip") as z:
                self.assertFalse(json.loads(z.read("coverage.json"))["complete"])
            (out/"per_run.csv").write_text("tampered")
            with self.assertRaises(ValueError):package(root,root/"new.zip",True)

if __name__=="__main__":unittest.main()
