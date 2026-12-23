import unittest,numpy as np
from warehouse_nav.counterfactual.geometry import candidate_library,labels
from warehouse_nav.counterfactual.repair_targets import construct_targets
try:
    import torch
except ModuleNotFoundError:torch=None

class TargetsTests(unittest.TestCase):
    def test_identity_and_valid_safe_targets(self):
        src=candidate_library();pose=np.array([0,0,0]);v=np.array([.3,0]);goal=np.array([1.2,0.])
        obs=[(1.1,0,.48,.48)]
        out=construct_targets(pose,v,goal,src,src,obs)
        source=labels(pose,v,goal,src,obs);target=labels(pose,v,goal,out['target'],obs)
        ok=source['certain'].astype(bool)&(~source['risk'].astype(bool))
        np.testing.assert_array_equal(out['target'][ok],src[ok])
        valid=out['valid'].astype(bool);self.assertTrue(valid.any())
        self.assertTrue((target['certain'][valid]==1).all());self.assertTrue((target['risk'][valid]==0).all())
    def test_mask_when_all_bad(self):
        src=candidate_library()
        out=construct_targets([0,0,0],[0,0],[1,0],src,src,[(0,0,3,3)])
        self.assertFalse(out['valid'].any());np.testing.assert_array_equal(out['target'],src)

@unittest.skipIf(torch is None,'PyTorch unavailable here')
class RepairTests(unittest.TestCase):
    def test_forward_backward(self):
        from warehouse_nav.counterfactual.repair_model import RepairNet,loss_for,METHODS
        m=RepairNet();rgb=torch.zeros(1,3,224,224,3,dtype=torch.uint8);depth=torch.ones(1,3,224,224,1)
        st=torch.zeros(1,4);src=torch.rand(1,1,16,10,2).repeat(1,3,1,1,1)
        target=src.clone();target[:,1,:, :,0]=0
        valid=torch.ones(1,3,16);risk=torch.zeros_like(valid);certain=torch.ones_like(valid)
        for method in METHODS:
            m.zero_grad();loss,*_=loss_for(m,(rgb,depth,st,src,target,valid,risk,certain),method,torch.tensor([.5]))
            loss.backward();self.assertTrue(torch.isfinite(loss).item())
            self.assertTrue(any(p.grad is not None for p in m.parameters()))
            a=m.repair(rgb[0],depth[0],st.repeat(3,1),src[0],method)
            self.assertEqual(a.shape,(3,16,10,2));self.assertTrue(torch.isfinite(a).all())
            self.assertTrue((a.abs()<=1).all())
if __name__=='__main__':unittest.main()
