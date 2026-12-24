"""Held-out matched static intervention plans and physical audit statistics.

No learned model, simulator result or Phase21A trajectory selects fixtures.
Contact events and geometric risk labels are distinct endpoints.
"""
import numpy as np
from warehouse_nav.simulation.scene_spec import SceneSpec
from warehouse_nav.counterfactual.geometry import labels,signed_clearance,box_clear_of_obstacles,MARGIN,HORIZON
from warehouse_nav.counterfactual.camera_calibration import compose_camera,visible_box_depth

PROTOCOL='cf21b_physical_intervention_plan_v1'
REPORT_PROTOCOL='cf21b_contact_audit_v1'
VIEWS=('nominal','left','right')
METHODS=('bce','nominal_cf','directional_cf','interaction_cf')
# Verified from the previously uploaded Phase17C seed42 checkpoint bytes.
FROZEN_HASHES={
    'bce':'dfe7d0414f0ab18fe70e41565d8af0cd00d6156e8f24e825f5a4fdfb74578762',
    'nominal_cf':'3c71eaa81fe3dd8b8fe90bdb8e6419c7521f05d80c99daa44fd873174097f42d',
    'directional_cf':'fe4649827231e6546ea0954d8408c013cb147817b5f0b7b3bdda7277588d5652',
    'interaction_cf':'14b110464688a3be428ef102ab20838105bad59704ecf85086cc6d802d62f96a'}

COHORTS={'default_bright':('default','bright',-4.15,.44,93000,1),
         'wide_dim':('wide','dim',4.70,.48,94000,-1)}
COUNT=12
COMMANDS=[(1.,-.85),(1.,0.),(1.,.85),(.55,-.65),(.55,.65),(0.,0.),(.25,0.)]
N=len(COMMANDS)
RESET_POS=.025
RESET_YAW=.04
RESET_V=.04
CONTACT_THRESHOLD=100.
POSE_PAIR=.035
YAW_PAIR=.06
VELOCITY_PAIR=.06

class PhysicalSpec(SceneSpec):
    def __init__(self,cohort,view):
        layout,light,y,dx,_,direction=COHORTS[cohort]
        super().__init__(layout,light,'none' if view=='nominal' else 'unmapped','a')
        object.__setattr__(self,'cohort',cohort);object.__setattr__(self,'view',view)
    def extras(self):
        if self.view=='nominal':return []
        _,_,y,dx,_,direction=COHORTS[self.cohort]
        # Left/right relative to approach direction.
        sign=(-direction if self.view=='left' else direction)
        return [(sign*dx,y,.48,.48)]

def specs(cohort):
    out={v:PhysicalSpec(cohort,v) for v in VIEWS}
    for v in VIEWS[1:]:
        if not box_clear_of_obstacles(out[v].extras()[0],out['nominal'].actual()):raise ValueError('Intervention box overlaps nominal geometry')
    return out

def wrap(x):return np.arctan2(np.sin(x),np.cos(x))

def make_fixture(cohort,seed):
    _,_,y,dx,_,direction=COHORTS[cohort];s=specs(cohort)
    rng=np.random.default_rng(seed)
    for _ in range(500):
        dist=rng.uniform(.91,.99);x=rng.uniform(-.045,.045)
        pose=np.array([x,y-direction*dist,direction*np.pi/2+rng.uniform(-.045,.045)])
        goal=pose[:2]+2.5*np.array([np.cos(pose[2]),np.sin(pose[2])])
        actions=np.array([np.tile(q,(HORIZON,1)) for q in COMMANDS],np.float32)
        # Deterministic per-fixture action ordering, same for every view.
        actions=actions[rng.permutation(N)]
        boxes=[s[v].extras()[0] for v in VIEWS[1:]]
        if any(abs(pose[0]-cx)<=l/2+.43 and abs(pose[1]-cy)<=w/2+.43 for v in VIEWS for cx,cy,l,w in s[v].actual()):continue
        if min(signed_clearance(pose[:2],s[v].actual()) for v in VIEWS)<.13:continue
        labs=[labels(pose,[0.,0.],goal,actions,s[v].actual()) for v in VIEWS]
        risk=np.stack([q['risk'] for q in labs]);certain=np.stack([q['certain'] for q in labs]).astype(bool)
        if risk[0].any():continue
        valid=certain.all(0)&(risk[0]==0)
        if not ((risk[1]>risk[2])&valid).any() or not ((risk[2]>risk[1])&valid).any():continue
        # Nominal mount / intrinsics visibility only; actual rendered depth is audited separately.
        q=np.array([np.cos(pose[2]/2),0,0,np.sin(pose[2]/2)])
        p,quat=compose_camera([pose[0],pose[1],.10],q)
        K=np.array([[224*24/36,0,111.5],[0,224*24/36,111.5],[0,0,1.]])
        if any(visible_box_depth(K,p,quat,b,(224,224))[1].sum()<200 for b in boxes):continue
        return dict(seed=int(seed),pose=pose.tolist(),goal=goal.tolist(),actions=actions.tolist(),
                    clearance=np.stack([q['clearance'] for q in labs]).tolist(),risk=risk.tolist(),certain=certain.astype(int).tolist())
    raise RuntimeError(f'Cannot generate predeclared fixture {cohort}/{seed}')

def make_plan(cohort,pilot=False):
    import json
    start=COHORTS[cohort][4]+(100 if pilot else 0);count=2 if pilot else COUNT
    return json.loads(json.dumps(dict(protocol=PROTOCOL,cohort=cohort,pilot=bool(pilot),
        views={v:s.metadata() for v,s in specs(cohort).items()},
        fixtures=[make_fixture(cohort,i) for i in range(start,start+count)])))

def validate_plan(plan):
    # Recreate from reserved seeds, independent of model or physics results.
    if plan!=make_plan(plan['cohort'],plan['pilot']):raise ValueError('Plan does not match deterministic protocol')
    return specs(plan['cohort'])

def reset_ok(requested,actual,state):
    a=np.asarray(actual,float);p=np.asarray(requested,float);s=np.asarray(state,float)
    return bool(np.linalg.norm(a[:2]-p[:2])<=RESET_POS and abs(wrap(a[2]-p[2]))<=RESET_YAW and np.all(abs(s[2:])<=RESET_V))

def pair_ok(rows):
    poses=np.array([r['start_pose'] for r in rows])
    velocities=np.array([r['initial_state'][2:] for r in rows])
    return bool(np.ptp(velocities,axis=0).max()<=VELOCITY_PAIR) and all(r['reset_pass'] and r['camera_pass'] for r in rows) and all(
        np.linalg.norm(a[:2]-b[:2])<=POSE_PAIR and abs(wrap(a[2]-b[2]))<=YAW_PAIR
        for a in poses for b in poses)

def physical_metrics(poses,forces,obstacles):
    p=np.asarray(poses,float);f=np.asarray(forces,float)
    if len(p)!=len(f)+1 or not len(f) or not np.isfinite(p).all() or not np.isfinite(f).all():raise ValueError('Invalid physical trajectory')
    clearance=float(signed_clearance(p[:,:2],obstacles).min())
    return dict(steps=len(f),peak_base_contact_force_n=float(f.max()),contact_event=bool((f>CONTACT_THRESHOLD).any()),
                measured_displacement_m=float(np.linalg.norm(p[-1,:2]-p[0,:2])),
                measured_path_length_m=float(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1).sum()),
                measured_yaw_change_rad=float(wrap(p[-1,2]-p[0,2])),
                executed_proxy_clearance_m=clearance,executed_proxy_hazard=bool(clearance<MARGIN))

def binary_metrics(y,prob):
    from scripts.evaluate_cf17_diagnostics import binary_metrics as old
    return old(np.asarray(y,int),np.asarray(prob,float))

def summarize(rows):
    """Match candidate identities across views; return contact and geometric results separately."""
    groups={}
    for r in rows:
        k=(r['cohort'],r['seed'],r['candidate']);v=r['view']
        if v in groups.setdefault(k,{}):raise ValueError('Duplicate physical trial')
        groups[k][v]=r
    eligible=[]
    for g in groups.values():
        if set(g)!=set(VIEWS):raise ValueError('Unpaired physical trial')
        if pair_ok([g[v] for v in VIEWS]):eligible.append(g)
    result=dict(triplets=len(groups),eligible_triplets=len(eligible),invalid_triplets=len(groups)-len(eligible),
                all_trials=len(rows),all_contact_events=sum(r['contact_event'] for r in rows),methods={})
    # Use physically executed outcome as target; no reuse of analytic labels.
    rr=[g[v] for g in eligible for v in VIEWS]
    y=np.array([r['contact_event'] for r in rr],int)
    geo=np.array([r['analytic_hazard'] for r in rr],int)
    cert=np.array([r['analytic_certain'] for r in rr],bool)
    result['by_view']={v:dict(trials=sum(r['view']==v for r in rows),
        contacts=sum(r['view']==v and r['contact_event'] for r in rows),
        reset_passes=sum(r['view']==v and r['reset_pass'] for r in rows),
        camera_passes=sum(r['view']==v and r['camera_pass'] for r in rows),
        mean_motion_m=float(np.mean([r['measured_displacement_m'] for r in rows if r['view']==v])))
        for v in VIEWS}
    result['analytic_vs_contact']=dict(certain_n=int(cert.sum()),
        analytic_hazard_count=int(geo.sum()),contact_events=int(y.sum()),
        true_positive=int(((geo==1)&(y==1)&cert).sum()),false_positive=int(((geo==1)&(y==0)&cert).sum()),
        false_negative=int(((geo==0)&(y==1)&cert).sum()),true_negative=int(((geo==0)&(y==0)&cert).sum()))
    for m in METHODS:
        p=np.array([r['predictions'][m]['probability'] for r in rr]);by_fixture={};all_gaps=[];mirror=[]
        for g in eligible:
            # Include switches with no nominal contact; no analytic labels in these masks.
            a,b,n=g['left'],g['right'],g['nominal']
            if n['contact_event'] or a['contact_event']==b['contact_event']:continue
            sign=1 if a['contact_event'] else -1
            delta=a['predictions'][m]['logit']-b['predictions'][m]['logit']
            mirror.append(sign*delta)
            f=by_fixture.setdefault((a['cohort'],a['seed']),{1:[],-1:[]});f[sign].append(delta)
        macro=[]
        for f in by_fixture.values():
            if f[1] and f[-1]:
                gaps=np.subtract.outer(f[1],f[-1]).ravel();all_gaps.extend(gaps.tolist())
                macro.append(float(np.mean((gaps>0)+.5*(gaps==0))))
        def acc(gaps):
            x=np.asarray(gaps);return float(np.mean((x>0)+.5*(x==0))) if len(x) else None
        fixture_scores={}
        for r in rr:
            k=(r['cohort'],r['seed'])
            fixture_scores.setdefault(k,[]).append((r['predictions'][m]['probability']-float(r['contact_event']))**2)
        macro_brier=float(np.mean([np.mean(v) for v in fixture_scores.values()])) if fixture_scores else None
        result['methods'][m]=dict(contact_fixture_macro_brier=macro_brier,contact=binary_metrics(y,p),analytic=binary_metrics(geo[cert],p[cert]),
            mirror_contact_switches=len(mirror),mirror_contact_order_accuracy=acc(mirror),
            contact_interaction_pairs=len(all_gaps),contact_bidirectional_fixtures=len(macro),
            contact_interaction_fixture_macro_accuracy=float(np.mean(macro)) if macro else None)
    for m in METHODS:
        b=result['methods'][m]['contact_fixture_macro_brier'];base=result['methods']['bce']['contact_fixture_macro_brier']
        result['methods'][m]['contact_macro_brier_minus_bce']=b-base if b is not None and base is not None else None
    return result
