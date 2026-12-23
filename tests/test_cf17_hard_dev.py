import unittest
import numpy as np
from warehouse_nav.simulation.scene_spec import SceneSpec
from warehouse_nav.counterfactual.hard_fixtures import make_hard_pair
from scripts.evaluate_cf17_diagnostics import summarize

class HardDevTests(unittest.TestCase):
    def test_mirrored_bidirectional(self):
        for seed in range(73400,73410):
            row=make_hard_pair(seed,SceneSpec().actual())
            p=np.array(row['pose']); bx=np.array(row['boxes'][1:])[:,:2]
            eye=p[:2]+.34*np.array([np.cos(p[2]),np.sin(p[2])])
            np.testing.assert_allclose(np.linalg.norm(bx[0]-eye),np.linalg.norm(bx[1]-eye))
            r=np.asarray(row['risk']);c=np.asarray(row['certain'],bool)
            valid=c.all(0)&(r[0]==0)
            self.assertTrue(np.any(valid&(r[1]==1)&(r[2]==0)))
            self.assertTrue(np.any(valid&(r[1]==0)&(r[2]==1)))
            np.testing.assert_array_equal(r[:,row['best'][0]],[0,1,0])
            self.assertEqual(np.asarray(row['actions']).shape,(16,10,2))
            self.assertEqual(row,make_hard_pair(seed,SceneSpec().actual()))
    def test_summary(self):
        r=np.array([[[0,0],[1,0],[0,1]]])
        c=np.ones_like(r)
        p=np.array([[[.1,.2],[.9,.1],[.1,.9]]])
        m=summarize(p,r,c,np.zeros_like(p))
        self.assertEqual(m['within_view_order']['accuracy'],1.)
        self.assertEqual(m['mirror_all']['accuracy'],1.)
        self.assertEqual(m['pooled']['auroc'],1.)
        self.assertEqual(m['selection']['analytic_risk'],0.)
        blind=np.broadcast_to(p.mean(2,keepdims=True),p.shape)
        self.assertEqual(summarize(blind,r,c,np.zeros_like(p))['within_view_order']['accuracy'],.5)
if __name__=='__main__':unittest.main()
