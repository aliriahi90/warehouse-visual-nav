"""Offline action calibration and sampling mass audit on the fixed expert split."""
import argparse,json
from pathlib import Path
import numpy as np

def summarize(target,prediction):
    target=np.asarray(target,float);pred=np.asarray(prediction,float)
    error=pred-target
    return dict(n=len(target),target_mean=target.mean(0).tolist(),prediction_mean=pred.mean(0).tolist(),
        bias=error.mean(0).tolist(),mae=np.abs(error).mean(0).tolist(),rmse=np.sqrt(np.square(error).mean(0)).tolist(),
        prediction_negative_v_fraction=float((pred[:,0]<-.02).mean()),
        prediction_near_zero_v_fraction=float((np.abs(pred[:,0])<.03).mean()))

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",required=True);p.add_argument("--checkpoints",nargs="+",required=True)
    p.add_argument("--output",required=True);p.add_argument("--split-seed",type=int,default=42);p.add_argument("--batch",type=int,default=8)
    a=p.parse_args()
    import h5py,torch
    from torch.utils.data import DataLoader
    from warehouse_nav.data.sequences import Sequences
    from warehouse_nav.data.diversity_sampler import sampling_probabilities
    from warehouse_nav.models.policy import Policy
    device="cuda" if torch.cuda.is_available() else "cpu"
    train=Sequences(a.data,"train",1,a.split_seed);val=Sequences(a.data,"val",1,a.split_seed)
    train_actions=[]
    with h5py.File(a.data,"r") as f:
        # Base-only Sequences index may be (key,t) or (path,key,t).
        for item in train.index:
            k,t=item[-2:];train_actions.append(f[k]["action"][t])
    y=np.asarray(train_actions)
    bins={"stopped":np.abs(y[:,0])<.03,"forward":y[:,0]>=.03,"strong_turn":np.abs(y[:,1])>=.4}
    mass={name:dict(count=int(mask.sum()),uniform=float(mask.mean()),priority_07=float(sampling_probabilities(train.window_scores,.7)[mask].sum()),
        priority_02=float(sampling_probabilities(train.window_scores,.2)[mask].sum())) for name,mask in bins.items()}
    result=dict(train_windows=len(train),val_windows=len(val),training_sampling_mass=mass,runs={})
    for path in a.checkpoints:
        ck=torch.load(path,map_location=device,weights_only=True)
        if ck["config"]["horizon"]!=1:raise ValueError("Audit expects one-step checkpoint")
        model=Policy(**ck["config"]).to(device);model.load_state_dict(ck["model"]);model.eval();ys=[];preds=[]
        with torch.inference_mode():
            for rgb,depth,state,act in DataLoader(val,batch_size=a.batch):
                pred=model.sample(rgb.to(device),depth.to(device),state.to(device))
                ys.extend(act[:,0].numpy());preds.extend(pred[:,0].cpu().numpy())
        yv=np.asarray(ys);pv=np.asarray(preds)
        masks={"all":np.ones(len(yv),bool),"stopped":np.abs(yv[:,0])<.03,"forward":yv[:,0]>=.03,"strong_turn":np.abs(yv[:,1])>=.4}
        result["runs"][path]={k:summarize(yv[m],pv[m]) for k,m in masks.items() if m.any()}
        del model
    t=json.dumps(result,indent=2);print(t);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(t)
if __name__=="__main__":main()
