import unittest
import numpy as np
try:
    import torch
except ModuleNotFoundError:
    torch=None

class AnalyticTrainingPlanTests(unittest.TestCase):
    def test_seed_samples_are_bidirectional(self):
        from warehouse_nav.counterfactual.hard_fixtures import make_hard_pair
        from warehouse_nav.simulation.scene_spec import SceneSpec
        for seed in range(71500,71510):
            row=make_hard_pair(seed,SceneSpec().actual())
            r=np.asarray(row['risk'],bool)
            reliable=np.asarray(row['certain'],bool).all(0)&(~r[0])
            self.assertTrue((reliable&r[1]&(~r[2])).any())
            self.assertTrue((reliable&(~r[1])&r[2]).any())

@unittest.skipIf(torch is None,'PyTorch unavailable on development host')
class InteractionTests(unittest.TestCase):
    def test_additive_cancellation_and_correct_order(self):
        from warehouse_nav.counterfactual.interaction import interaction_terms
        risk=torch.tensor([[[0,0],[1,0],[0,1]]])
        certain=torch.ones_like(risk)
        correct=torch.tensor([[[-2.,-2.],[3.,-3.],[-3.,3.]]],requires_grad=True)
        t=interaction_terms(correct,risk,certain)
        self.assertEqual(t['interaction'].item(),0.)
        self.assertEqual(t['directional'].item(),0.)
        self.assertEqual(t['interaction_pairs'].item(),1)
        additive=torch.tensor([[[4.,-1.],[6.,1.],[9.,4.]]])
        self.assertAlmostEqual(interaction_terms(additive,risk,certain)['interaction'].item(),1.)
        shifted=correct+torch.tensor([[[1.],[4.],[-2.]]])+torch.tensor([[[2.,-1.]]])
        self.assertAlmostEqual(interaction_terms(shifted,risk,certain)['interaction'].item(),t['interaction'].item())
        wrong=correct.detach().clone();wrong[:,1:]=-wrong[:,1:];wrong.requires_grad_()
        term=interaction_terms(wrong,risk,certain)['interaction'];self.assertGreater(term.item(),1.)
        term.backward();self.assertTrue(torch.isfinite(wrong.grad).all());self.assertGreater(wrong.grad.abs().sum().item(),0.)
    def test_single_direction_no_extra_loss(self):
        from warehouse_nav.counterfactual.interaction import interaction_terms
        r=torch.tensor([[[0,0],[1,1],[0,0]]]);l=torch.zeros_like(r,dtype=torch.float)
        t=interaction_terms(l,r,torch.ones_like(r))
        self.assertEqual(t['interaction'].item(),0.)
        self.assertEqual(t['directional'].item(),0.)
        self.assertEqual(t['bidirectional_fixtures'].item(),0)
    def test_uncertainty_masks(self):
        from warehouse_nav.counterfactual.interaction import interaction_terms
        r=torch.tensor([[[0,0],[1,0],[0,1]]]);c=torch.ones_like(r);c[0,2,1]=0
        t=interaction_terms(torch.zeros_like(r,dtype=torch.float),r,c)
        self.assertEqual(t['interaction_pairs'].item(),0)
if __name__=='__main__':unittest.main()
