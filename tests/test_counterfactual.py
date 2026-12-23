"""Run with python -m unittest discover -s tests -p test_counterfactual.py."""
import unittest
import numpy as np
from warehouse_nav.counterfactual.geometry import (
    candidate_library, integrate, signed_clearance, make_pair, projected_box_pixels, MARGIN
)

class GeometryTests(unittest.TestCase):
    def test_clearance(self):
        box=[(1.,0.,.4,.4)]
        self.assertAlmostEqual(float(signed_clearance([0.,0.],box)),.37)
        self.assertLess(float(signed_clearance([1.,0.],box)),0.)
    def test_stopping(self):
        path=integrate([0.,0.,0.],[.6,0.],np.zeros((10,2)))
        self.assertGreater(path[-1,0],0.)
        self.assertLess(path[-1,0],.25)
        self.assertTrue(np.allclose(path[:,1],0.))
    def test_unicycle(self):
        p=integrate([0.,0.,0.],[.6,0.],np.tile([.5,0.],(10,1)))
        np.testing.assert_allclose(p[-1,:2],[.6,0.],atol=1e-9)
        self.assertEqual(len(candidate_library()),16)
    def test_projection(self):
        # Camera at x=.34, z=.45, box near face x=1.0.
        K=np.array([[149.,0,112.],[0,149.,112.],[0,0,1.]])
        d0=np.full((224,224,1),5.);d1=d0.copy();box=[1.24,0.,.48,.48]
        d1[52:173,59:166,0]=.66
        good,expected=projected_box_pixels([0.,0.,0.],box,K,d0,d1)
        self.assertGreater(good,1000);self.assertGreater(expected,good*.8)
        stale,_=projected_box_pixels([0.,0.,0.],box,K,d0,d0)
        self.assertEqual(stale,0)
    def test_pair(self):
        from warehouse_nav.simulation.scene_spec import SceneSpec
        obs=SceneSpec().actual()
        p=make_pair(71000,obs);self.assertEqual(p,make_pair(71000,obs))
        j=p['best'][0];r=np.array(p['risk']);c=np.array(p['certain'])
        self.assertEqual(r[:,j].tolist(),[0,1,0]);self.assertTrue(c[:,j].all())
        self.assertTrue(all(i>=0 for i in p['best']))
        for scene,i in enumerate(p['best']):
            self.assertGreaterEqual(p['clearance'][scene][i],MARGIN)
    def test_ranking(self):
        try:import torch
        except ImportError:self.skipTest('PyTorch unavailable; run on Isaac workstation')
        from warehouse_nav.counterfactual.risk import RiskNet,objective
        risk=torch.tensor([[[0.,1.],[1.,0.],[0.,1.]]])
        good=torch.tensor([[[-1.,1.],[1.,-1.],[-1.,1.]]],requires_grad=True)
        loss,diag=objective(good,risk,torch.ones_like(risk))
        self.assertAlmostEqual(diag['ranking'].item(),0.)
        bad,info=objective(-good,risk,torch.ones_like(risk))
        self.assertGreater(bad.item(),loss.item());bad.backward()
        net=RiskNet();out=net(torch.zeros(2,224,224,3,dtype=torch.uint8),torch.ones(2,224,224,1),torch.zeros(2,4),torch.zeros(2,16,10,2))
        self.assertEqual(tuple(out.shape),(2,16));out.mean().backward()
if __name__=='__main__':unittest.main()
