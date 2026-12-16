import unittest
import numpy as np
from warehouse_nav.simulation.scene_spec import SceneSpec,sample_scene_scenario
from warehouse_nav.data.scenario_sampler import clear_line
from warehouse_nav.planning.astar import Grid
from warehouse_nav.rl.common import compose_action,shaped_reward
from scripts.diagnose_policy import diagnose
from scripts.audit_bc_actions import summarize

class TestSceneAndPPO(unittest.TestCase):
    def test_default_legacy(self):
        obstacles=[];y=-10+2.5+1.2/2
        while y+1.2/2<10-2.5:
            for x in (-5.5,5.5):obstacles.append((x,y,8.,1.2))
            y+=1.2+2.5
        obstacles += [(0,10,30,.2),(0,-10,30,.2),(15,0,.2,20),(-15,0,.2,20)]
        import json
        self.assertEqual(json.dumps(SceneSpec().actual()),json.dumps(obstacles))
    def test_unmapped_geometry(self):
        s=SceneSpec("offset","dim","unmapped","b")
        self.assertEqual(len(s.actual())-len(s.planning()),3)
        self.assertNotEqual(s.extras(),SceneSpec("offset","dim","unmapped","a").extras())
        init=dict(obstacle_clearance=.6,minimum_goal_distance=5.,random_start=True,random_heading=True)
        sc=sample_scene_scenario(s,12000,"heading_recovery",init,True)
        real=Grid(s.actual(),inflation=.6)
        self.assertTrue(real.free(real.cell(sc.start)));self.assertTrue(real.free(real.cell(sc.goal)))
        self.assertFalse(all(clear_line(real,a,b) for a,b in zip(sc.path[:-1],sc.path[1:])))
        self.assertGreater(len(real.plan(sc.start,sc.goal)),1)
        sc2=sample_scene_scenario(s,12000,"heading_recovery",init,True)
        np.testing.assert_array_equal(sc.path,sc2.path)
    def test_compose(self):
        np.testing.assert_allclose(compose_action([.4,.1],[0,0]),[.4,.1])
        np.testing.assert_allclose(compose_action([.95,-.9],[1,-1]),[1,-1])
        np.testing.assert_allclose(compose_action([.95,-.9],[.2,-.3],"direct"),[.2,-.3])
        with self.assertRaises(ValueError):compose_action([0,0],[np.nan,0])
    def test_reward(self):
        self.assertEqual(shaped_reward(1,[0,0],[0,0],1.),1.)
        self.assertLess(shaped_reward(1,[.2,0],[0,0],.3),1.)
    def test_diagnostic(self):
        r=dict(episodes=[dict(seed=1,scenario="straight",outcome="timeout",trajectory=[[0,0,0]]*101,
             commands=[[.2,0]]*100,goal=[3,0])])
        d=diagnose(r)
        self.assertEqual(d["rows"][0]["tail_classification"],"command_tracking_or_contact_stall")
        self.assertEqual(d["rows"][0]["tail_path_m"],0)
    def test_action_stats(self):
        s=summarize([[.4,0],[0,.2]],[[.3,0],[.1,.1]])
        np.testing.assert_allclose(s["bias"],[0,-.05],atol=1e-9)
    def test_context_compatibility(self):
        try:import torch
        except ImportError:self.skipTest("torch unavailable")
        from warehouse_nav.models.policy import Policy
        p=Policy(backbone="state",head="deterministic",horizon=1).eval()
        rgb=torch.zeros(1,224,224,3);depth=torch.zeros(1,224,224,1);state=torch.ones(1,4)
        with torch.inference_mode():torch.testing.assert_close(p.sample(rgb,depth,state),p.sample_from_context(p.context(rgb,depth,state)))
if __name__=="__main__":unittest.main()
