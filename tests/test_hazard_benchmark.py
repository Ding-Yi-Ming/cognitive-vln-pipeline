"""CPU-only regressions for the independent hazard benchmark."""
from scripts.benchmark_hazards import group, house_objects, metrics, mask_from_marks

def test_inventory_uses_raw_category_and_habitat_coordinates(tmp_path):
    p=tmp_path/"scene.house"
    p.write_text("C 7 20 swimming_pool 40 misc 0 0 0 0 0\n"
                 "O 3 1 7 1 2 3 1 0 0 0 1 0 4 5 6 0 0 0 0 0 0 0 0\n")
    r=house_objects(p)[0]
    assert r["group"]=="pool" and r["object_id"]==3
    assert r["center"]==[1,3,-2] and r["half_extents"]==[4,5,6]
    assert group("pool table") is None
    assert group("water bottle") is None
    assert group("dark rug")=="rug"

def test_confusion_matrix_and_missing_denominators():
    rows=[({"water_present":a},{"water_detected":b})
          for a,b in [("yes",True),("yes",False),("no",True),("no",False)]]
    r=metrics(rows)
    assert (r["tp"],r["fn"],r["fp"],r["tn"])==(1,1,1,1)
    assert r["recall"]==r["precision"]==r["false_positive_rate"]==.5
    assert metrics([])["recall"] is None

def test_only_water_masks_contribute():
    polygon=[[0,0],[1,0],[1,1],[0,1]]
    assert not mask_from_marks([{"category":"glass","polygon":polygon}],(5,5)).any()
    assert mask_from_marks([{"category":"swimming_pool","polygon":polygon}],(5,5)).all()
