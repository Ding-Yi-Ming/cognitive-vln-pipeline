from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import numpy as np
from PIL import Image

from cognitive_vln.mapping.original_photos import teacher_photo_evidence
from cognitive_vln.reasoning.coverage_acquisition import CoverageAcquisition, acquisition_decision
from cognitive_vln.reasoning.landmark_mapping import _prepare_detection_images


def camera():
    return {"position":[0.,1.25,0.],"rotation_xyzw":[0.,0.,0.,1.],
            "fx":32.,"fy":32.,"cx":15.5,"cy":15.5,"width":32,"height":32}


def mapping(**overrides):
    return {"coverage_acquisition":{"enabled":True,**overrides}}


class CoverageAcquisitionTests(TestCase):
    def test_repeated_views_and_probe(self):
        d=np.full((32,32),2.,np.float32)
        rgb=np.zeros((32,32,3),np.uint8)
        sampler=CoverageAcquisition(mapping(probe_every=3))
        self.assertTrue(sampler.select(camera(),d,rgb)["selected"])
        self.assertFalse(sampler.select(camera(),d,rgb)["selected"])
        self.assertFalse(sampler.select(camera(),d,rgb)["selected"])
        self.assertEqual(sampler.select(camera(),d,rgb)["reason"],"coverage_probe")
        self.assertEqual(sampler.report()["selected_views"],2)

    def test_local_novel_surface_and_appearance(self):
        sampler=CoverageAcquisition(mapping())
        d=np.full((32,32),2.,np.float32)
        rgb=np.zeros((32,32,3),np.uint8)
        sampler.select(camera(),d,rgb)
        d[0:7,0:7]=1.
        decision=sampler.select(camera(),d,rgb)
        self.assertEqual(decision["reason"],"new_surface")
        rgb[8:16,8:16]=255
        self.assertEqual(sampler.select(camera(),d,rgb)["reason"],"new_appearance")

    def test_missing_depth_is_not_silently_pruned(self):
        sampler=CoverageAcquisition(mapping())
        rgb=np.zeros((32,32,3),np.uint8)
        d=np.full((32,32),2.,np.float32);d[0:8,0:8]=0.
        sampler.select(camera(),d,rgb)
        self.assertFalse(sampler.select(camera(),d,rgb)["selected"])
        rgb[0:8,0:8]=255
        self.assertEqual(sampler.select(camera(),d,rgb)["reason"],"new_appearance")

    def test_source_independent_and_restore(self):
        d=np.full((32,32),2.,np.float32)
        rgb=np.zeros((32,32,3),np.uint8)
        a=CoverageAcquisition(mapping(probe_every=3))
        b=CoverageAcquisition({**mapping(probe_every=3),"original_photos":{"enabled":True}})
        with TemporaryDirectory() as temp:
            p=Path(temp)
            Image.fromarray(rgb).save(p/"view.jpg")
            np.save(p/"depth.npy",d)
            rows=[]
            for i in range(3):
                first=a.select(camera(),d,rgb)
                self.assertEqual(first,b.select(camera(),d,rgb))
                rows.append({"id":str(i),"views":{"front":{"rgb":"view.jpg","depth":"depth.npy","camera":camera()}},
                             "semantic_acquisition":{"front":first}})
            restored=CoverageAcquisition(mapping(probe_every=3))
            restored.restore(rows,p,np.load)
            self.assertEqual(restored.select(camera(),d,rgb),a.select(camera(),d,rgb))

    def test_prerender_honors_acquisition_manifest(self):
        class FakeImages:
            def path(self,frame,view,record):
                return Path(view+".jpg")
            def __exit__(self,*args):
                pass
        cam=camera()
        record={"camera":cam}
        other={**record,"camera":{**cam,"position":[1.,1.25,0.]}}
        frame={"id":"f0","views":{"front":record,"left":other},
               "semantic_acquisition":{"front":{"selected":True},"left":{"selected":False}}}
        self.assertEqual(acquisition_decision(frame,"left")["selected"],False)
        def no_depth(_):
            raise AssertionError("stored online plan should not be selected twice")
        with TemporaryDirectory() as temp:
            frames={"f0":frame}
            cfg={"mapping":mapping()}
            selected=_prepare_detection_images(cfg,frames,FakeImages(),Path(temp),dense=False,depth_loader=no_depth)
            self.assertEqual(set(selected),{"f0:front"})
            dense=_prepare_detection_images(cfg,frames,FakeImages(),Path(temp),dense=True,depth_loader=no_depth)
            self.assertEqual(set(dense),{"f0:front","f0:left"})

    def test_gpt_payload_has_no_official_pose_and_no_exif(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            exif=Image.Exif();exif[270]="original camera xyz secret"
            Image.new("RGB",(32,32),"red").save(root/"source.jpg",exif=exif)
            record={"rgb":"source.jpg","photo_id":"uuid","camera":{"position":[8,9,10]},
                    "position_difference_m":.3,"rotation_xyzw":[0,0,0,1]}
            images,context=teacher_photo_evidence([record,record],root,4,2)
            self.assertEqual(context,[{"image_index_1based":3}])
            self.assertEqual(len(images),1)
            with Image.open(images[0]) as photo:
                self.assertFalse(photo.getexif())
