"""Open-loop simulator contact audit; no learned policy chooses or guards actions."""
import argparse,traceback
from pathlib import Path
import numpy as np
from warehouse_nav.counterfactual.physical_audit import (VIEWS,METHODS,FROZEN_HASHES,N,HORIZON,REPORT_PROTOCOL,validate_plan,
    reset_ok,physical_metrics,CONTACT_THRESHOLD)
from warehouse_nav.counterfactual.geometry import labels
from warehouse_nav.counterfactual.camera_calibration import camera_from_robot,audit_depth
from warehouse_nav.rl.ppo13_common import read_json,sha256,atomic_json
from scripts.traffic_shutdown import close_app

def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',required=True)
    p.add_argument('--view',choices=VIEWS,required=True);p.add_argument('--risk-dir',type=Path,required=True)
    p.add_argument('--development-summary',required=True);p.add_argument('--output',type=Path,required=True)
    AppLauncher.add_app_launcher_args(p);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    plan=read_json(a.plan);specs=validate_plan(plan);spec=specs[a.view]
    d=read_json(a.development_summary)
    if not d['complete'] or not d['training_verified'] or d['protocol']!='cf20d_multiseed_summary_v1':raise ValueError('Require verified Phase20D summary')
    meta=read_json(a.risk_dir/'plan.json')
    hashes={m:sha256(a.risk_dir/f'{m}.pt') for m in METHODS}
    if (sha256(a.risk_dir/'plan.json')!=d['settings']['repair_metadata']['phase17c_plan_sha256'] or
        hashes!=FROZEN_HASHES or hashes['interaction_cf']!=d['settings']['risk_sha256'] or meta['seed']!=42 or tuple(meta['methods'])!=METHODS):
        raise ValueError('Frozen risk model provenance mismatch')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.enable_cameras=True;app=AppLauncher(a).app;finished=False
    try:
        import torch
        from warehouse_nav.counterfactual.risk import RiskNet
        from warehouse_nav.simulation.isaac.navigation_env import WarehouseNavEnv
        models={}
        for m in METHODS:
            ck=torch.load(a.risk_dir/f'{m}.pt',map_location='cpu',weights_only=True)
            if ck['method']!=m or ck['metadata']!=meta:raise ValueError('Risk model metadata mismatch: '+m)
            model=RiskNet().to(a.device);model.load_state_dict(ck['model']);model.eval();models[m]=model
        env=WarehouseNavEnv(a.device,not a.headless,max_steps=HORIZON+1,scene_spec=spec)
        rows=[];report=dict(protocol=REPORT_PROTOCOL,complete=False,cohort=plan['cohort'],pilot=plan['pilot'],
                           view=a.view,plan_sha256=sha256(a.plan),development_summary_sha256=sha256(a.development_summary),
                           risk_plan_sha256=sha256(a.risk_dir/'plan.json'),risk_checkpoint_sha256=hashes,
                           risk_training_seed=42,scene=spec.metadata(),horizon=HORIZON,contact_threshold_n=CONTACT_THRESHOLD,rows=rows)
        for f in plan['fixtures']:
            actions=np.asarray(f['actions'],np.float32)
            for i in range(N):
                if not app.is_running():raise RuntimeError('Interrupted')
                obs,_=env.reset(seed=f['seed'],options=dict(start=f['pose'],goal=f['goal']))
                start=np.asarray(env.pose()).copy();state=obs['state'].copy()
                good=reset_ok(f['pose'],start,state)
                initial_force=float(env.contact.data.net_forces_w.norm(dim=-1).max())
                # Nominal: neither phantom carton may appear in depth. Intervened: the actual carton must.
                K=env.camera.data.intrinsic_matrices[0].detach().cpu().numpy();p,q=camera_from_robot(env.robot)
                checks={v:audit_depth(obs['depth'],K,p,q,specs[v].extras()[0]) for v in VIEWS[1:]}
                camera_good=(all(z['expected_pixels']>=30 and z['match_fraction']<.20 for z in checks.values()) if a.view=='nominal'
                             else checks[a.view]['passed'])
                if not np.isfinite(np.r_[start,state,initial_force]).all():raise RuntimeError('Invalid reset')
                predictions={}
                with torch.inference_mode():
                    r=torch.from_numpy(obs['rgb'][None]).to(a.device);dep=torch.from_numpy(obs['depth'][None]).to(a.device)
                    st=torch.from_numpy(state[None]).to(a.device);ac=torch.from_numpy(actions[i:i+1][None]).to(a.device)
                    for m,model in models.items():
                        logit=float(model(r,dep,st,ac)[0,0].cpu())
                        if not np.isfinite(logit):raise RuntimeError('Nonfinite prediction')
                        predictions[m]=dict(logit=logit,probability=float(1/(1+np.exp(-np.clip(logit,-60,60)))))
                # Labels recomputed at measured initial state, not just the planned reset.
                lab=labels(start,state[2:],np.asarray(f['goal']),actions[i:i+1],spec.actual())
                poses=[start.tolist()];forces=[];measured=[];ended=False;unexpected=False
                for cmd in actions[i]:
                    obs,_,done,trunc,info=env.step(cmd)
                    poses.append(np.asarray(info['pose']).tolist());forces.append(float(info['contact_force']))
                    measured.append(obs['state'][2:].tolist())
                    if done or trunc:
                        ended=True;unexpected=not bool(info['collision']);break
                pm=physical_metrics(poses,forces,spec.actual())
                # Keep every physically attempted trial. Failed gates affect matched eligibility only.
                reset_pass=bool(good and initial_force<=CONTACT_THRESHOLD and not unexpected)
                row=dict(cohort=plan['cohort'],seed=f['seed'],view=a.view,candidate=i,start_pose=start.tolist(),
                         requested_pose=f['pose'],initial_state=state.tolist(),goal=f['goal'],command=actions[i].tolist(),
                         initial_contact_force_n=initial_force,reset_pass=reset_pass,camera_pass=bool(camera_good),
                         camera_checks=checks,predictions=predictions,analytic_clearance_m=float(lab['clearance'][0]),
                         analytic_hazard=bool(lab['risk'][0]),analytic_certain=bool(lab['certain'][0]),
                         poses=poses,forces=forces,measured_velocity=measured,unexpected_terminal=unexpected,terminated=ended,**pm)
                rows.append(row);atomic_json(a.output,report)
                print('trial',f['seed'],a.view,i,'reset',reset_pass,'camera',camera_good,
                      'contact',pm['contact_event'],'peak',round(pm['peak_base_contact_force_n'],2),flush=True)
        if len(rows)!=len(plan['fixtures'])*N:raise RuntimeError('Incomplete trials')
        report['complete']=True;atomic_json(a.output,report);finished=True
    except BaseException:
        traceback.print_exc();raise
    finally:close_app(app,a.headless,finished)

if __name__=='__main__':main()
