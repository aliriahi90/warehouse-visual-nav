"""Held-out mask, localization and tracking audit using renderer annotations only as labels."""
import argparse,json,time
from pathlib import Path
import numpy as np

def stats(values):
    return dict(n=len(values),median=float(np.median(values)) if values else None,p90=float(np.percentile(values,90)) if values else None)

def main():
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",required=True);p.add_argument("--data",nargs="+",required=True)
    p.add_argument("--role",choices=["val","test"],default="test");p.add_argument("--device",default="cuda:0");p.add_argument("--output",required=True);a=p.parse_args()
    from warehouse_nav.perception.mask_model import LearnedMaskDetector
    from warehouse_nav.perception.perception_data import read_manifest,validate_splits,FIELDS
    from warehouse_nav.perception.rgbd_tracker import detect_red_box,CVTracker
    import torch
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True);meta=ck["metadata"]
    if a.role=="test":validate_splits({"train":meta["train"],"val":meta["val"],"test":a.data})
    elif set(a.data)!=set(meta["val"]):raise ValueError("Validation paths differ from checkpoint")
    detector=LearnedMaskDetector(a.checkpoint,a.device)
    result={}
    for method in ("red","learned"):
        tp=fp=fn=visible=negative=matched=negative_fp=track_visible=track_matched=0
        position_errors=[];velocity_errors=[];latency=[];track_errors=[];by_sequence=[]
        for root in map(Path,a.data):
            manifest=read_manifest(root,a.role)
            for seq in manifest["sequences"]:
                d={k:np.load(root/seq["name"]/f"{k}.npy",mmap_mode="r",allow_pickle=False) for k in FIELDS}
                tr=CVTracker(dt=.1*seq["stride"]);record=[]
                for i in range(seq["frames"]):
                    args=tuple(np.array(d[k][i],copy=True) for k in ("rgb","depth","K","camera_pos","camera_quat"))
                    t=time.perf_counter()
                    det,mask=detect_red_box(*args) if method=="red" else detector.detect(*args)
                    latency.append((time.perf_counter()-t)*1000)
                    gt=d["mask"][i].astype(bool);mask=np.asarray(mask,bool);inter=int((gt&mask).sum());union=int((gt|mask).sum())
                    tp+=inter;fp+=int((~gt&mask).sum());fn+=int((gt&~mask).sum())
                    is_visible=bool(gt.sum()>=12);visible+=is_visible;negative+=not is_visible
                    error=float(np.linalg.norm(det.xy-d["actor_xy"][i])) if det is not None else None
                    good=bool(det is not None and is_visible and error<=.5 and inter/max(1,union)>=.1)
                    matched+=good;negative_fp+=bool(not is_visible and det is not None)
                    if is_visible and det is not None:position_errors.append(error)
                    item=dict(step=int(d["step"][i]),visible=is_visible,predicted=det is not None,matched=good,position_error_m=error,mask_iou=inter/max(1,union))
                    if seq["kind"]=="rollout":
                        est=tr.step(det)
                        confirmed=est["status"] in ("observed","coasting")
                        if is_visible:
                            track_visible+=1
                            if confirmed:
                                e=float(np.linalg.norm(np.asarray(est["xy"])-d["actor_xy"][i]))
                                track_errors.append(e);velocity_errors.append(float(np.linalg.norm(np.asarray(est["velocity"])-d["actor_velocity"][i])))
                                track_matched+=e<=.5
                        item.update(track=est)
                    record.append(item)
                by_sequence.append(dict(root=str(root),seed=seq["seed"],kind=seq["kind"],frames=record))
        result[method]=dict(pixel_iou=tp/max(1,tp+fp+fn),pixel_precision=tp/max(1,tp+fp),pixel_recall=tp/max(1,tp+fn),
            visible_frames=visible,negative_frames=negative,matched_visible_fraction=matched/max(1,visible),
            negative_detection_rate=negative_fp/max(1,negative),conditional_position_error_m=stats(position_errors),
            visible_rollout_frames=track_visible,correct_track_visible_fraction=track_matched/max(1,track_visible),
            conditional_track_error_m=stats(track_errors),conditional_velocity_error_mps=stats(velocity_errors),
            detector_geometry_latency_ms=stats(latency),sequences=by_sequence)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(role=a.role,checkpoint=a.checkpoint,data=a.data,metrics=result,
        limitations="Visibility defined by >=12 render-semantic pixels. Correct measurement requires mask IoU >=0.1 and center error <=0.5m. Conditional errors must be reported beside coverage. Oracle ego pose; one controlled cube actor. No control integration."),indent=2,allow_nan=False))
    print(json.dumps({k:{x:y for x,y in v.items() if x!="sequences"} for k,v in result.items()},indent=2),flush=True)
if __name__=="__main__":main()
