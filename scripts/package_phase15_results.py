"""Package verified Phase 15 tables and plans (no checkpoints or training images)."""
import argparse
import csv
import json
from pathlib import Path
import zipfile

from scripts.run_final_benchmark import GROUPS
from scripts.run_policy_ablation import digest


def package(root, output, allow_partial=False):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError(output)
    files, all_runs, all_aggregates, missing = [], [], [], []
    locked_sources = None
    shared_artifacts = {}
    for group in GROUPS:
        directory = root/group
        if not (directory/"complete.json").is_file():
            missing.append(group)
            continue
        done = json.loads((directory/"complete.json").read_text())
        plan = json.loads((directory/"plan.json").read_text())
        if plan["smoke"] or plan["group"] != group:
            raise ValueError("Smoke or wrong-group result cannot enter final package")
        if locked_sources is None:
            locked_sources = plan["sources"]
        elif locked_sources != plan["sources"]:
            raise ValueError("Source fingerprints differ across final suites")
        for name, sha in plan["hashes"].items():
            if name in shared_artifacts and shared_artifacts[name] != sha:
                raise ValueError(f"Shared artifact changed across final suites: {name}")
            shared_artifacts[name] = sha
        if done["plan_sha256"] != digest(directory/"plan.json") or done["summary_sha256"] != digest(directory/"summary.json"):
            raise ValueError(f"Plan/summary modified: {group}")
        if set(done["reports"]) != {j["id"] for j in plan["jobs"]}:
            raise ValueError(f"Report coverage mismatch: {group}")
        for key, sha in done["reports"].items():
            if digest(directory/(key+".json")) != sha:
                raise ValueError(f"Report modified: {group}/{key}")
        names = ["plan.json","complete.json","summary.json","per_run.csv","aggregate.csv"]
        if group == "ppo-curve":names.append("learning_curves.json")
        if (directory/"learning_curves.png").is_file():names.append("learning_curves.png")
        if group.startswith("traffic"):names.append("preflight.json")
        for name in names[2:]:
            if done["derived"].get(name) != digest(directory/name):
                raise ValueError(f"Derived artifact modified: {group}/{name}")
        files.extend((directory/name,f"{group}/{name}") for name in names)
        summary=json.loads((directory/"summary.json").read_text())
        all_runs.extend(dict(group=group,**r) for r in summary["per_run"])
        all_aggregates.extend(dict(group=group,**r) for r in summary["aggregate"])
    if missing and not allow_partial:
        raise RuntimeError(f"Missing final suites: {', '.join(missing)}. --allow-partial marks a progress-only pack.")
    if not all_runs:
        raise RuntimeError("No verified results")
    import io
    def csv_text(rows):
        stream=io.StringIO(newline="")
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader();writer.writerows(rows)
        return stream.getvalue()
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for path,name in files:z.write(path,name)
        z.writestr("all_per_run.csv",csv_text(all_runs))
        z.writestr("all_aggregate.csv",csv_text(all_aggregates))
        z.writestr("coverage.json",json.dumps(dict(complete=not missing,missing=missing,groups=[g for g in GROUPS if g not in missing],
            note="Original full episode reports are not included; retain locally for reproducibility."),indent=2))
    print(f"Verified evidence package: {output}; missing groups: {missing}")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default="runs/phase15_final")
    p.add_argument("--output",default="runs/phase15_paper_evidence.zip")
    p.add_argument("--allow-partial",action="store_true")
    a=p.parse_args()
    package(a.root,a.output,a.allow_partial)

if __name__=="__main__":main()
