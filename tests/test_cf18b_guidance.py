import unittest
import numpy as np
from warehouse_nav.counterfactual.flow_guidance import brake_bank
try:
    import torch
except ModuleNotFoundError:
    torch=None

class BrakeBankTests(unittest.TestCase):
    def test_fixed_budget_and_stop(self):
        a=np.full((16,10,2),.6,np.float32);b=brake_bank(a)
        self.assertEqual(b.shape,a.shape);np.testing.assert_array_equal(b[:8],a[:8])
        self.assertTrue((b[8]==0).all());self.assertTrue((b[8:,:,0]<=a[:8,:,0]).all())
        with self.assertRaises(ValueError):brake_bank(a[:5])

@unittest.skipIf(torch is None,'PyTorch unavailable here')
class GuidanceTests(unittest.TestCase):
    def test_projection(self):
        from warehouse_nav.counterfactual.flow_guidance import project_rms
        ref=torch.zeros(3,4,10,2);x=torch.ones_like(ref)
        p=project_rms(x,ref,.25);self.assertTrue(torch.allclose(p,torch.full_like(p,.25)))
    def test_zero_and_positive_guidance(self):
        from warehouse_nav.counterfactual.flow_guidance import flow_trace,guided_flow,optimize_endpoint
        class Flow:
            def decode(self,c,x,t):return torch.zeros_like(x)
        class Dummy:
            def gradient(self,a):
                g=torch.zeros_like(a);g[...,0]=1.;return g
        noise=torch.full((3,4,10,2),.5);ctx=torch.zeros(3,1,2)
        cc,trace=flow_trace(Flow(),ctx,noise,8)
        self.assertTrue(torch.equal(guided_flow(Flow(),cc,trace,Dummy(),0),noise))
        guided=guided_flow(Flow(),cc,trace,Dummy(),1.,.3)
        self.assertTrue((guided[...,0]<.5).all());self.assertTrue(torch.allclose(guided[...,1],noise[...,1]))
        self.assertLessEqual(float((guided-noise).square().mean((-2,-1)).sqrt().max()),.30001)
        direct=optimize_endpoint(noise,Dummy(),4)
        self.assertTrue((direct[...,0]<.5).all())
    def test_cached_critic_gradient(self):
        from warehouse_nav.counterfactual.risk import RiskNet
        from warehouse_nav.counterfactual.flow_guidance import CachedCritic
        m=RiskNet().eval();rgb=torch.zeros(1,224,224,3,dtype=torch.uint8)
        depth=torch.ones(1,224,224,1);state=torch.zeros(1,4);a=torch.rand(1,4,10,2)
        with torch.no_grad():p=m(rgb,depth,state,a).sigmoid()
        c=CachedCritic(m,rgb,depth,state)
        self.assertTrue(torch.allclose(p,c.scores(a),atol=1e-5))
        g=c.gradient(a);self.assertEqual(g.shape,a.shape);self.assertTrue(torch.isfinite(g).all())
        self.assertGreater(g.abs().sum().item(),0.)
        self.assertTrue(all(p.grad is None for p in m.parameters()))
if __name__=='__main__':unittest.main()
