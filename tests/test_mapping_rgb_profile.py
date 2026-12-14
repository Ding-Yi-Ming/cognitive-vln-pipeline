"""Mapping resolution must not change the official navigation sensor profile."""
from copy import deepcopy

import numpy as np
from PIL import Image
from cognitive_vln.mapping.capture_profile import capture_sensors, image_tile
from cognitive_vln.mapping.manual import preview


def test_independent_capture_and_navigation_profile():
    cfg={"sensors":{"rgb_resolution":224,"depth_resolution":256,"hfov_deg":90},
         "mapping":{"capture_rgb_resolution":648,"capture_panoramic":True,
                    "range_sensor":{"enabled":True},"detector_rgb_resolution":648,
                    "detector_imgsz":1008}}
    before=deepcopy(cfg)
    sensors=capture_sensors(cfg)
    assert cfg==before
    assert sensors["rgb_resolution"]==648
    assert sensors["depth_resolution"]==256
    assert sensors["hfov_deg"]==90
    assert sensors["panoramic"] and sensors["mapping_range"]["enabled"]
    assert cfg["sensors"]["rgb_resolution"]==224
    assert image_tile(cfg)==648


def test_legacy_capture_profile():
    cfg={"sensors":{"rgb_resolution":224,"depth_resolution":256},"mapping":{}}
    assert capture_sensors(cfg)["rgb_resolution"]==224


def test_panorama_preserves_native_view_size(tmp_path):
    colors=[(230,20,20),(20,230,20),(20,20,230),(210,210,20)]
    obs={"views":{name:{"rgb":np.full((648,648,3),color,dtype=np.uint8)}
                  for name,color in zip(("front","left","back","right"),colors)}}
    path=tmp_path/"view.jpg"
    preview(path,obs,{},[0,0,0],"Test")
    with Image.open(path) as img:
        assert img.size==(1296,1411)
        for i,color in enumerate(colors):
            # Native extent, not a 330-pixel thumbnail centered in a tile.
            x=(i%2)*648+610
            y=(i//2)*668+20+610
            assert np.max(np.abs(np.array(img.getpixel((x,y)),dtype=int)-color))<=5


def test_single_view_preserves_native_size(tmp_path):
    path=tmp_path/"front.jpg"
    preview(path,{"rgb":np.full((648,648,3),120,dtype=np.uint8)}, {}, [0,0,0],"Test")
    with Image.open(path) as img:
        assert img.size==(680,743)
        assert abs(img.getpixel((610,630))[0]-120)<=3
