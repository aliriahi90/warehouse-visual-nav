"""Run role-disjoint, appearance-disjoint collection sub-processes."""
import argparse,json,subprocess,sys
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument("--output-dir",required=True);p.add_argument("--preset",choices=["pilot","full"],default="pilot")
    p.add_argument("--seed",type=int,default=50000);p.add_argument("--device",default="cuda:0");a=p.parse_args()
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=False)
    e,v,s=(3,24,3) if a.preset=="pilot" else (12,60,2)
    schedule=[("train","red","normal"),("train","blue","dim"),("train","green","bright"),("train","yellow","normal"),
              ("val","purple","normal"),("test","gray","dim"),("test","teal","bright")]
    plan={"train":[],"val":[],"test":[]}
    for i,(role,color,lighting) in enumerate(schedule):
        path=out/f"{role}_{color}_{lighting}"
        cmd=[sys.executable,"-u","-m","scripts.collect_traffic_perception","--headless","--device",a.device,
             "--role",role,"--color",color,"--lighting",lighting,"--seed",str(a.seed+i*1000),
             "--episodes",str(e),"--views",str(v),"--stride",str(s),"--output",str(path)]
        print("Running",cmd,flush=True);subprocess.run(cmd,check=True)
        d=json.loads((path/"manifest.json").read_text())
        if not d["complete"]:raise RuntimeError(f"Incomplete {path}")
        plan[role].append(str(path))
        (out/"completed_splits.json").write_text(json.dumps(plan,indent=2))
    print(json.dumps(plan,indent=2),flush=True)
if __name__=="__main__":main()
