import unittest
import numpy as np
from warehouse_nav.uncertainty.statistics import candidate_statistics,calibrate,auroc,Gate,decide
from scripts.compare_hybrid import intervention_summary,compare_hybrid

class StatisticsTests(unittest.TestCase):
    def test_medoid_and_dispersion(self):
        x=np.array([[[0.,0.],[.3,0.],[.9,0.]],[[.2,.1],[.2,.1],[.2,.1]]])
        a,s=candidate_statistics(x)
        np.testing.assert_allclose(a,[[.3,0],[.2,.1]])
        np.testing.assert_allclose(s,[np.std([0,.3,.9]),0],atol=1e-8)
    def test_invalid_candidates(self):
        for x in ([[[0,0]]],[[[0,0],[0,np.nan]]],[[[0,0],[2,0]]]):
            with self.assertRaises(ValueError):candidate_statistics(x)
    def test_rank_auc(self):
        self.assertEqual(auroc([0,1,2,3],[0,0,1,1]),1)
        self.assertEqual(auroc([3,2,1,0],[0,0,1,1]),0)
        self.assertEqual(auroc([1,1,1,1],[0,1,1,0]),.5)
        self.assertIsNone(auroc([1,2],[1,1]))
    def test_threshold_ties(self):
        c=calibrate([0,0,.1,.2],[.01,.4,.1,.7],.25,.2)
        self.assertEqual(c["selected"]["threshold"],0)
        self.assertEqual(c["selected"]["coverage"],.5)
        self.assertEqual(c["selected"]["accepted_large_error_rate"],.5)
    def test_gate(self):
        g=Gate(.5,.8,2)
        self.assertFalse(g.update(.5))
        self.assertTrue(g.update(.6))
        self.assertTrue(g.update(.3))
        self.assertTrue(g.update(.45)) # reset release count
        self.assertTrue(g.update(.3))
        self.assertFalse(g.update(.3))
        self.assertTrue(g.update(float("inf")))
    def test_decision_ablation(self):
        a=np.array([.4,.1]);f=np.array([.1,.2]);calls=[]
        def fallback():calls.append(1);return f,False
        for mode,uncertain,safe,expected in [
            ("raw",True,False,"learned"),("uncertainty",False,False,"learned"),
            ("shield",True,True,"learned"),("hybrid",False,True,"learned"),
            ("uncertainty",True,True,"fallback"),("shield",False,False,"fallback"),
            ("hybrid",True,False,"fallback")]:
            self.assertEqual(decide(mode,a,uncertain,safe,fallback,lambda _:True)[1],expected)
        self.assertEqual(len(calls),3)
        self.assertEqual(decide("hybrid",a,True,True,fallback,lambda _:False)[1],"stop")
        self.assertEqual(decide("raw",None,True,False,fallback,lambda _:True)[1],"stop")
    def test_interventions(self):
        row=dict(steps=3,controller_sources=["learned","fallback","stop"],intervention_reasons=["none","shield","both"],
                 disagreement=[.1,.4,.6],unsafe_proposal=[False,True,True],gate_active=[False,False,True])
        r=intervention_summary({"episodes":[row]})
        self.assertAlmostEqual(r["learned_fraction"],1/3)
        self.assertAlmostEqual(r["intervention_fraction"],2/3)
        self.assertEqual(r["source_switches"],2)
        row["gate_active"]=[]
        with self.assertRaises(ValueError):intervention_summary({"episodes":[row]})
    def test_comparison_identity(self):
        row=dict(seed=20000,scenario="straight",start=[0,0,0],goal=[1,0],planned_length=1,
                 final_distance=.1,outcome="success",path_length=1,sim_seconds=.1,steps=1,
                 controller_sources=["learned"],intervention_reasons=["none"],disagreement=[.1],unsafe_proposal=[False],gate_active=[False])
        raw=dict(episodes=[row],policy="uncertainty-evaluation",mode="raw",requested_episodes=1,
                 scenario_hash="same",settings={"threshold":.5},sensor_mode="full")
        hybrid=dict(raw,mode="hybrid")
        self.assertEqual(compare_hybrid([("raw",raw),("hybrid",hybrid)])["runs"]["raw"]["success_rate"],1)
        with self.assertRaises(ValueError):compare_hybrid([("raw",raw),("hybrid",dict(hybrid,settings={"threshold":.4}))])


try:
    import torch
except ImportError:
    torch=None

@unittest.skipIf(torch is None,"torch unavailable")
class PredictorSmokeTests(unittest.TestCase):
    def test_cvae_and_ensemble(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from warehouse_nav.models.policy import Policy
        from warehouse_nav.uncertainty.predictor import Predictor,validate_calibration
        old_threads=torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with TemporaryDirectory() as tmp:
                def save(head,seed):
                    torch.manual_seed(seed)
                    cfg=dict(backbone="cnn",head=head,horizon=2,d=16)
                    model=Policy(**cfg)
                    path=Path(tmp)/f"{head}_{seed}.pt"
                    torch.save(dict(config=cfg,model=model.state_dict(),training={"seed":seed}),path)
                    return path
                rgb=np.zeros((2,224,224,3),np.uint8)
                depth=np.ones((2,224,224,1),np.float32)
                state=np.zeros((2,4),np.float32)
                for paths in ([save("cvae",1)],[save("deterministic",2),save("deterministic",3)]):
                    p=Predictor(paths,"cpu",samples=3)
                    a,s=p.predict(rgb,depth,state)
                    self.assertEqual(a.shape,(2,2));self.assertEqual(s.shape,(2,))
                    self.assertTrue(np.isfinite(s).all());self.assertTrue((np.abs(a)<=1).all())
                    calibration={"predictor":p.identity,"metrics":{"selected":{"threshold":.2}}}
                    self.assertEqual(validate_calibration(calibration,p),.2)
                    with self.assertRaises(ValueError):validate_calibration(dict(calibration,predictor={}),p)
        finally:
            torch.set_num_threads(old_threads)

if __name__=="__main__":unittest.main()
