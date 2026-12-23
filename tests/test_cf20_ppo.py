import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from warehouse_nav.rl.cf20 import *
from warehouse_nav.counterfactual.depth_recovery import densify
from warehouse_nav.counterfactual.closed_loop_plan import make_plan

class TestCF20(unittest.TestCase):
    def test_zero_residual_and_bounded_horizon(self):
        a=np.linspace(-1,1,20,dtype=np.float32).reshape(10,2)
        np.testing.assert_array_equal(compose_chunk(a,np.zeros(2)),a)
        b=compose_chunk(np.zeros((10,2)),[1,-1]);np.testing.assert_allclose(b[0],[.2,-.2])
        self.assertLess(abs(b[-1,0]),abs(b[0,0]))
        self.assertLessEqual(np.abs(compose_chunk(a,[10,-10])).max(),1)

    def test_matched_reward_ablation(self):
        args=dict(raw=.5,active=True,modified_logit=-1.,base_logit=-2.,residual=[.5,-.5],intervened=True)
        a,b,c=[reward_parts(mode=m,**args) for m in MODES]
        for x in (a,b,c):
            self.assertAlmostEqual(x['intervention_penalty'],.05);self.assertAlmostEqual(x['residual_penalty'],.0025)
            self.assertAlmostEqual(x['excess_logit'],1.)
        self.assertAlmostEqual(a['reward']-b['reward'],b['absolute_penalty'])
        self.assertAlmostEqual(b['reward']-c['reward'],.02)
        args.update(modified_logit=-3.)
        b,c=[reward_parts(mode=m,**args) for m in ('absolute','counterfactual')]
        self.assertEqual(b['reward'],c['reward']);self.assertEqual(c['relative_penalty'],0.)

    def test_inactive_and_clip(self):
        a=reward_parts(.1,'counterfactual',False,None,None,[1,1],True)
        self.assertIsNone(a['modified_risk']);self.assertEqual(a['absolute_penalty'],0.)
        self.assertEqual(a['residual_penalty'],0.);self.assertAlmostEqual(a['reward'],.05)
        a=reward_parts(.1,'counterfactual',True,20.,-20.,[0,0],False)
        self.assertAlmostEqual(a['relative_penalty'],.04)

    def test_features_fixed_dimension_inactive(self):
        x=features(np.ones(128),[1,2,.5,.2],np.zeros((10,2)),.01,[1,0,0,0,0,0],[0,0],128)
        self.assertEqual(x.shape,(161,));self.assertEqual(x.dtype,np.float32)
        z=features(np.zeros(128),np.zeros(4),np.zeros((10,2)),0.,[0,1,1,0,0,0],[0,0],128)
        self.assertTrue(np.isfinite(z).all())

    def test_new_training_plan(self):
        t=make_plan('hard',3,83000)
        self.assertEqual([m['seed'] for m in t['missions']],[83000,83001,83002])
        self.assertEqual(t,make_plan('hard',3,83000))
        full=make_plan('hard',24,83000);order=balanced_missions(full['missions'])
        self.assertEqual(len(set(tuple(m['target_box']) for m in order[:3])),3)
        self.assertEqual(sorted(m['seed'] for m in order),list(range(83000,83024)))

    def test_matched_checkpoint_metadata(self):
        import tempfile,json
        from scripts.evaluate_cf20_ppo import matched_checkpoints
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            shared=dict(protocol=PROTOCOL,parameters=PARAMETERS,guard_parameters=GUARD_PARAMETERS,
                commit_parameters=COMMIT_PARAMETERS,base=BASE,samples=SAMPLES,flow_steps=FLOW_STEPS,
                repair_steps=REPAIR_STEPS,risk_weight=RISK_WEIGHT,noise_seed=NOISE_SEED,
                flow_sha256='a',risk_sha256='b',repair_sha256={'paired_bridge':'c'},repair_metadata={},
                cohort='hard',condition='clutter',mission_seeds=[83000],steps=128,initial_policy_sha256='same')
            for mode in MODES:
                p=root/mode;p.mkdir();(p/'model.zip').write_bytes(mode.encode())
                train=dict(shared,mode=mode);r=dict(protocol=PROTOCOL,complete=True,metadata=train,
                    actual_steps=128,checkpoint_sha256=sha256(p/'model.zip'))
                (p/'training_plan.json').write_text(json.dumps(train));(p/'complete.json').write_text(json.dumps(r))
            meta=dict(shared,mission_seeds=[81000])
            self.assertEqual(set(matched_checkpoints(root,meta)),set(MODES))
            with self.assertRaises(ValueError):matched_checkpoints(root,dict(meta,mission_seeds=[83000]))
            p=root/'counterfactual';train=json.loads((p/'training_plan.json').read_text());train['initial_policy_sha256']='different'
            r=json.loads((p/'complete.json').read_text());r['metadata']=train
            (p/'training_plan.json').write_text(json.dumps(train));(p/'complete.json').write_text(json.dumps(r))
            with self.assertRaises(ValueError):matched_checkpoints(root,meta)

    def test_shared_core_one_tick_and_zero_residual_mock(self):
        class Arr:
            def __getitem__(self,k):return self
            def detach(self):return self
            def cpu(self):return self
            def numpy(self):return np.eye(3)
        class Sim:
            def __init__(self):
                self.obstacles=[];self.camera=SimpleNamespace(data=SimpleNamespace(intrinsic_matrices=Arr()));self.robot=None;self.p=np.zeros(3)
            def pose(self):return self.p
            def obs(self):return dict(rgb=np.zeros((2,2,3),np.uint8),depth=np.ones((2,2,1),np.float32),state=np.zeros(4,np.float32))
            def reset(self,seed,options):
                self.p=np.array(options['start'],float);return self.obs(),{}
            def step(self,cmd):
                self.p=self.p.copy();self.p[0]+=float(cmd[0])*.1
                return self.obs(),.1,False,False,dict(pose=self.p.copy(),contact_force=0.,success=False,collision=False)
        class Base:
            dim=128
            def select(self,*args):return dict(context=np.ones(128),chunk=np.tile([.3,0.],(10,1)).astype(np.float32),risk=.1,index=1)
            def paired_logits(self,selected,modified):return -2.,-2.
        m=dict(seed=83000,start=[0.,0.,0.],goal=[2.,0.],path=densify(np.array([[0.,0.],[2.,0.]])).tolist())
        core=NavCore(Sim(),Base(),SimpleNamespace(planning=lambda:[]),'counterfactual')
        with patch('warehouse_nav.rl.cf20.camera_from_robot',return_value=(np.zeros(3),np.array([1.,0,0,0]))),patch('warehouse_nav.rl.cf20.obstacle_points',return_value=np.empty((0,2))):
            f=core.reset(m);self.assertEqual(f.shape,(161,))
            f,r,done,trunc,row=core.step(np.zeros(2,np.float32))
            np.testing.assert_allclose(row['proposal'],[.3,0])
            np.testing.assert_allclose(row['command'],[.3,0]);self.assertTrue(row['policy_active'])
            self.assertEqual(row['relative_penalty'],0.);self.assertEqual(len(core.trajectory),2)
            self.assertEqual(core.step_index,1)
if __name__=='__main__':unittest.main()
