import unittest
from unittest.mock import patch
from types import SimpleNamespace
from warehouse_nav.rl.cf21a_breakaway import BreakawayCore
import numpy as np
from warehouse_nav.counterfactual.breakaway import Breakaway,PARAMETERS
from warehouse_nav.planning.astar import Grid
from scripts.audit_cf21a_breakaway_motion import motion_metrics

class TestBreakaway(unittest.TestCase):
    def setUp(self):
        self.p=np.array([.01,.01,0.]);self.v=np.zeros(2);self.turn=[.22,.65];self.grid=Grid([])
    def trigger(self,r):
        self.assertFalse(r.observe(self.turn,self.p,self.p))
        self.assertFalse(r.observe(self.turn,self.p,self.p))
        self.assertTrue(r.observe(self.turn,self.p,self.p))
    def test_trigger_and_exact_pulse(self):
        r=Breakaway();self.trigger(r)
        for _ in range(PARAMETERS['prime_steps']):
            self.assertTrue(r.pending)
            cmd,reason,safe=r.command(self.grid,self.p,self.v,True)
            self.assertTrue(safe);self.assertEqual(reason,'breakaway_forward')
            np.testing.assert_allclose(cmd,[.3,0])
        self.assertFalse(r.pending);self.assertEqual((r.triggers,r.completed,r.blocked),(1,1,0))
        for _ in range(PARAMETERS['cooldown_ticks']):self.assertFalse(r.observe(self.turn,self.p,self.p))
        self.trigger(r)
    def test_nonstall_commands(self):
        r=Breakaway()
        for _ in range(10):
            self.assertFalse(r.observe([.3,0],self.p,self.p))
            self.assertFalse(r.observe(self.turn,self.p,self.p+[.005,0,0]))
            self.assertFalse(r.observe(self.turn,self.p,self.p+[0,0,.04]))
            self.assertFalse(r.observe(self.turn,self.p,self.p,False))
        self.assertEqual(r.triggers,0)
    def test_blocked_and_recheck(self):
        r=Breakaway();self.trigger(r)
        self.assertEqual(r.command(self.grid,self.p,self.v,True)[1],'breakaway_forward')
        # Obstacle only in the prospective stroke, not under the robot.
        g=Grid([]);g.blocked[g.cell([.21,.01])]=True
        self.assertTrue(g.free(g.cell(self.p[:2])))
        cmd,reason,_=r.command(g,self.p,self.v,True)
        self.assertEqual(reason,'breakaway_blocked');np.testing.assert_array_equal(cmd,[0,0])
        self.assertFalse(r.pending);self.assertEqual((r.completed,r.blocked),(0,1))
    def test_route_invalidation(self):
        r=Breakaway();self.trigger(r)
        self.assertEqual(r.command(self.grid,self.p,self.v,False)[1],'breakaway_blocked')
    def test_shared_core_integration(self):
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
                self.p=self.p.copy()
                if abs(cmd[1])<.01:self.p[0]+=float(cmd[0])*.1
                return self.obs(),.1,False,False,dict(pose=self.p.copy(),contact_force=0.,success=False,collision=False)
        class Base:
            dim=128
            def select(self,*args):return dict(context=np.ones(128),chunk=np.tile([.22,.65],(10,1)).astype(np.float32),risk=.1,index=1)
            def paired_logits(self,selected,modified):return -2.,-2.
        mission=dict(seed=91000,start=[0.,0.,0.],goal=[2.,0.],path=[[i/5,0.] for i in range(11)])
        core=BreakawayCore(Sim(),Base(),SimpleNamespace(planning=lambda:[]),'standard')
        with patch('warehouse_nav.rl.cf21a_breakaway.camera_from_robot',return_value=(np.zeros(3),np.array([1.,0,0,0]))),patch('warehouse_nav.rl.cf21a_breakaway.obstacle_points',return_value=np.empty((0,2))):
            f=core.reset(mission)
            self.assertEqual(f.shape,(161,))
            for i in range(8):
                f,_,_,_,row=core.step(np.zeros(2,np.float32))
                self.assertEqual(row['breakaway_active'],i>=3)
                if i>=3:
                    self.assertFalse(row['policy_active'])
                    self.assertIsNone(row['modified_risk'])
                    np.testing.assert_allclose(row['command'],[.3,0])
            self.assertEqual(core.breakaway.completed,1)
            self.assertEqual(core.step_index,8);self.assertEqual(len(core.trajectory),9)
            self.assertTrue(core.active)
            episode=core.episode()
            self.assertAlmostEqual(episode['breakaway_fraction'],5/8)
            self.assertAlmostEqual(episode['total_intervention_fraction'],5/8)

    def test_gate_includes_recovery_contact_and_budget(self):
        rec=[dict(pose=[0,0,0])]
        pose=np.zeros(3)
        for i in range(17):
            prime=3<=i<8
            pose+=np.array([.03,0,0]) if prime else np.array([0,0,.04])
            rec.append(dict(pose=pose.tolist(),breakaway_active=prime,contact_force=0.))
        m=motion_metrics(rec,[0,.65],False,1,0,False)
        self.assertTrue(m['passed']);self.assertEqual(m['physical_ticks'],17)
        self.assertAlmostEqual(m['total_displacement_m'],.15)
        self.assertAlmostEqual(m['requested_displacement_m'],0.)
        rec[5]['contact_force']=101.
        self.assertFalse(motion_metrics(rec,[0,.65],False,1,0,False)['passed'])
        self.assertFalse(motion_metrics(rec,[0,.65],False,1,1,False)['passed'])

if __name__=='__main__':unittest.main()
