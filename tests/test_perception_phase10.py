import importlib.util,json,tempfile,unittest
from pathlib import Path
import numpy as np
from warehouse_nav.perception.annotations import semantic_mask,target_view
from warehouse_nav.perception.perception_data import FORMAT,FIELDS,write_sequence,validate_splits
from warehouse_nav.perception.rgbd_tracker import detection_from_mask

class AnnotationTests(unittest.TestCase):
    def test_integer_label(self):
        ids=np.array([[0,12,7],[12,7,0]],np.int32)
        mask,labels=semantic_mask(ids,{"idToLabels":{"0":{"class":"BACKGROUND"},"7":{"class":"shelf"},"12":{"class":"traffic_actor"}}})
        np.testing.assert_array_equal(mask,ids==12);self.assertEqual(labels,[12])
    def test_negative_frame_no_label(self):
        m,ids=semantic_mask(np.zeros((3,4,1),np.int32),{"idToLabels":{"0":{"class":"BACKGROUND"}}})
        self.assertEqual(m.sum(),0);self.assertEqual(ids,[])
    def test_invalid_annotation_not_silently_negative(self):
        with self.assertRaises(ValueError):semantic_mask(np.zeros((3,4,4),np.uint8),{"idToLabels":{}})
        with self.assertRaises(ValueError):semantic_mask(np.zeros((3,4),np.int32),{})
    def test_target_views(self):
        from warehouse_nav.simulation.scene_spec import SceneSpec
        for seed in range(50000,50012):
            start,yaw,track=target_view(seed,SceneSpec())
            self.assertGreater(np.linalg.norm(start-track.position(0)),1.5);self.assertTrue(np.isfinite(yaw))
    def test_geometry(self):
        depth=np.full((100,100,1),20.,np.float32);mask=np.zeros((100,100),bool)
        mask[30:70,35:65]=True;depth[mask]=2.
        det=detection_from_mask(mask,depth,np.array([[100,0,50],[0,100,50],[0,0,1]]),[0,0,.45],[.5,-.5,.5,-.5])
        self.assertIsNotNone(det);self.assertLess(np.linalg.norm(det.xy-[2.325,0]),.15)
    def test_split_and_file_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            def make(role,seed):
                root=Path(tmp)/role;root.mkdir()
                frame=dict(rgb=np.zeros((4,4,3),np.uint8),depth=np.ones((4,4,1),np.float16),
                    mask=np.ones((4,4),np.uint8),K=np.eye(3),camera_pos=np.zeros(3),camera_quat=np.array([1,0,0,0]),
                    actor_xy=np.zeros(2),actor_velocity=np.zeros(2),step=np.int32(0))
                row=write_sequence(root,"sample",[frame],dict(seed=seed,kind="view",stride=1))
                self.assertEqual(row["positive_frames"],1)
                self.assertEqual(np.load(root/"sample"/"rgb.npy",mmap_mode="r").shape,(1,4,4,3))
                (root/"manifest.json").write_text(json.dumps(dict(format=FORMAT,complete=True,role=role,sequences=[row])))
                return root
            train=make("train",1);val=make("val",2);test=make("test",1)
            validate_splits({"train":[train],"val":[val]})
            with self.assertRaises(ValueError):validate_splits({"train":[train],"test":[test]})

@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch not installed in build environment")
class TorchTests(unittest.TestCase):
    def test_forward_backward(self):
        import torch
        from warehouse_nav.perception.mask_model import RGBDMaskNet,rgbd_tensor,segmentation_loss
        m=RGBDMaskNet();x=rgbd_tensor(torch.zeros(2,32,32,3,dtype=torch.uint8),torch.ones(2,32,32,1))
        logits=m(x);self.assertEqual(tuple(logits.shape),(2,1,32,32))
        loss=segmentation_loss(logits,torch.zeros_like(logits));loss.backward();self.assertTrue(torch.isfinite(loss))
if __name__=="__main__":unittest.main()
