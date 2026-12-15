"""Validate episode boundaries, dimensions, numeric ranges and local goals."""
import argparse,json
import h5py,numpy as np

def inspect(path):
    errors=[]; rows=[]
    with h5py.File(path,'r') as f:
        for key,g in f.items():
            if key.startswith('pending_'):
                errors.append(f'{key}: incomplete episode (resume collection)'); continue
            if not key.startswith('episode_'): continue
            try:
                n=len(g['action']); assert n>0
                shapes={'rgb':(224,224,3),'depth':(224,224,1),'state':(4,),'action':(2,),'pose':(3,),'lidar':(360,),'waypoint':(2,),'time':(),'reward':(),'terminated':(),'truncated':(),'blocked':()}
                for name,shape in shapes.items(): assert g[name].shape==(n,*shape),name+' shape'
                for i in range(0,n,64):
                    sl=slice(i,i+64); a=g['action'][sl]; d=g['depth'][sl]; s=g['state'][sl]; pose=g['pose'][sl]; delta=g['waypoint'][sl]-pose[:,:2]; c=np.cos(pose[:,2]); sn=np.sin(pose[:,2]); expected=np.stack([c*delta[:,0]+sn*delta[:,1],-sn*delta[:,0]+c*delta[:,1]],1)
                    assert np.isfinite(a).all() and (abs(a)<=1.00001).all(),'action range'
                    assert np.isfinite(d).all() and (d>=0).all() and (d<=20).all(),'depth range'
                    assert np.isfinite(s).all() and np.allclose(s[:,:2],expected,atol=1e-4),'state alignment'
                assert np.allclose(g['time'][:],np.arange(n)*.1),'timestamps'
                end=g['terminated'][:]|g['truncated'][:]; assert end[-1] and not end[:-1].any(),'episode boundary'
                outcome=str(g.attrs['outcome']); assert outcome in ('success','collision','timeout','stagnation'),'outcome'; assert bool(g['terminated'][-1])==(outcome in ('success','collision')),'termination mismatch'
                if f.attrs.get('schema') in ('warehouse-v3','warehouse-dagger-v1'):
                    for name,shape in {'executed_action':(n,2),'valid_label':(n,), 'event_type':(n,), 'stagnant':(n,), 'sampling_priority':(n,), 'recovery_trigger':(n,), 'contact_force':(n,), 'visual_change':(n,)}.items():
                        assert g[name].shape==shape, name+' shape'
                    a=g['executed_action'][:]; assert np.isfinite(a).all() and (abs(a)<=1.00001).all(),'executed action range'
                    valid=g['valid_label'][:].astype(bool)
                    assert not np.any(valid & g['blocked'][:].astype(bool)),'invalid label mask'
                    if f.attrs.get('schema')=='warehouse-v3':
                        assert not np.any(valid & g['stagnant'][:].astype(bool)),'stagnant label mask'
                    else:
                        assert g.attrs.get('collection_method')=='dagger','collection method'
                        student=g['student_action'][:]; assert student.shape==(n,2) and np.isfinite(student).all() and (abs(student)<=1.00001).all(),'student action'
                        disagreement=g['disagreement'][:]; assert disagreement.shape==(n,) and np.isfinite(disagreement).all() and (disagreement>=0).all(),'disagreement'
                        events=g['event_type'][:]; assert np.isin(events,[b'expert',b'student',b'shield_expert',b'shield_stop']).all(),'event type'
                        assert np.allclose(a[events==b'student'],student[events==b'student']),'student command mismatch'
                        teacher_events=np.isin(events,[b'expert',b'shield_expert'])
                        assert np.allclose(a[teacher_events],g['action'][:][teacher_events]),'teacher command mismatch'
                        assert np.allclose(a[events==b'shield_stop'],0),'shield stop mismatch'
                    score=g['sampling_priority'][:];assert np.isfinite(score).all() and (score>=0).all(),'priority range'
                    assert 'scenario_type' in g.attrs and 'final_pose' in g and 'final_rgb' in g,'missing metadata'
                rows.append(dict(episode=key,steps=n,outcome=outcome))
            except (AssertionError,KeyError,ValueError) as e: errors.append(f'{key}: {e}')
    return dict(episodes=len(rows),successful=sum(r['outcome']=='success' for r in rows),frames=sum(r['steps'] for r in rows),errors=errors,details=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); a=p.parse_args(); result=inspect(a.data); print(json.dumps(result,indent=2)); raise SystemExit(1 if result['errors'] or not result['episodes'] else 0)
