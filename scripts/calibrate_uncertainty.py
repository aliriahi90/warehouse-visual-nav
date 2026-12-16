"""Select a disagreement threshold using held-out expert windows, never final rollout seeds."""
import argparse,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True);p.add_argument("--checkpoint",action="append",required=True)
    p.add_argument("--samples",type=int,default=6);p.add_argument("--flow-steps",type=int,default=8)
    p.add_argument("--batch",type=int,default=4);p.add_argument("--split-seed",type=int,default=42);p.add_argument("--seed",type=int,default=12345)
    p.add_argument("--target-coverage",type=float,default=.8);p.add_argument("--error-threshold",type=float,default=.2)
    p.add_argument("--output",required=True);a=p.parse_args()
    if a.batch<1:p.error("Positive batch required")
    if not 0<a.target_coverage<=1 or not a.error_threshold>0:p.error("Invalid coverage/error threshold")
    import torch,numpy as np
    from torch.utils.data import DataLoader
    from warehouse_nav.data.sequences import Sequences
    from warehouse_nav.uncertainty.predictor import Predictor,sha256
    from warehouse_nav.uncertainty.statistics import calibrate
    torch.manual_seed(a.seed);device="cuda" if torch.cuda.is_available() else "cpu"
    predictor=Predictor(a.checkpoint,device,a.samples,a.flow_steps)
    ds=Sequences(a.data,"val",predictor.horizon,a.split_seed)
    for meta in predictor.metadata:
        if meta.get("split_seed")!=a.split_seed or set(meta.get("val_episodes",[]))!=set(ds.episode_keys):
            raise ValueError("Validation split differs from checkpoint training metadata")
        if set(meta.get("train_episodes",[])).intersection(ds.episode_keys):
            raise ValueError("Training/validation episode overlap")
    scores=[];errors=[]
    for i,(rgb,depth,state,target) in enumerate(DataLoader(ds,batch_size=a.batch)):
        action,score=predictor.predict(rgb,depth,state)
        error=np.linalg.norm(action-target[:,0].numpy(),axis=-1)
        scores.extend(score.tolist());errors.extend(error.tolist())
        if i%50==0:print(f"Calibration windows: {len(scores)}/{len(ds)}",flush=True)
    metrics=calibrate(scores,errors,a.target_coverage,a.error_threshold)
    print("Calibration complete; fingerprinting dataset (may take time for large HDF5 files)...",flush=True)
    out=dict(version="uncertainty-calibration-v1",predictor=predictor.identity,
             checkpoints=a.checkpoint,data=a.data,data_sha256=sha256(a.data),split_seed=a.split_seed,
             seed=a.seed,validation_episodes=ds.episode_keys,metrics=metrics,
             limitation="Held-out expert action error proxy; not calibrated collision risk. Validation was also used for checkpoint selection.")
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(out,indent=2,allow_nan=False))
    print(json.dumps(out,indent=2,allow_nan=False),flush=True)
if __name__=="__main__":main()
