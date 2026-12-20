"""CPU regressions for important measured-surface identity and shape routing."""
import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, encode_surface
from cognitive_vln.semantic.landmark_geometry import (measured_cells, nested_core_pairs,
    nested_core_merges, shape_risk_from_cells, landmark_shape_risk, thickness_rejection)
from cognitive_vln.semantic.instance_labeler import freeze_instances, load_frozen, apply_labels
from cognitive_vln.semantic.landmark_mapping import annotate_landmarks, VALIDATION_PROMPT, GPT_REPAIR_PROMPT
from test_landmark_mapping import row, checks, verdict


def grid(nx, ny, nz, origin=(0., 0., 0.)):
    return np.array([[x, y, z] for x in range(nx) for y in range(ny)
                     for z in range(nz)], dtype=float) * GRAPH_VOXEL_M + .010 + origin


def candidate(eid, category, points, poses=1):
    r = row(eid, category)
    r["category"] = category
    original = r["attributes"][0]
    for i in range(poses):
        o = deepcopy(original)
        o["frame"] = f"{eid}{i}:front"
        o["values"].update({GRAPH_FIELD: encode_surface(points, GRAPH_VOXEL_M),
            "category": category, "camera_xyz": [float(i), 0., 1.],
            "center_xyz": points.mean(0).tolist(), "bounds_xyz": [points.min(0).tolist(), points.max(0).tolist()]})
        r["attributes"].append(o)
    r["attributes"].pop(0)
    r["views"] = [o["frame"] for o in r["attributes"]]
    r["position"] = points.mean(0).tolist()
    return r


def accepted(rows):
    return {eid: {"status": "confirmed", "category": r["category"], "issues": [],
                  "requires_external_review": False, "suspect_refs": []}
            for eid, r in rows.items()}


def labels(rows):
    return {k:r["category"] for k,r in rows.items()}


class LandmarkGeometryTests(unittest.TestCase):
    def fixture(self):
        # Same exact voxel counts and one-way containment as real rejected
        # sofa fragments s01691/s02144, without scene-specific code or IDs.
        sofa = grid(65, 19, 10)[:12176]
        a = np.vstack((sofa[:1335], grid(8, 1, 1, (5., 0., 0.))))
        b = sofa[-1731:]
        return {"large": candidate("large", "sofa", sofa),
                "seat_a": candidate("seat_a", "chair", a),
                "seat_b": candidate("seat_b", "chair", b)}

    def test_real_count_asymmetry_preserves_carrier_and_no_mask_inheritance(self):
        rows = self.fixture()
        original = deepcopy(rows)
        pairs = nested_core_pairs(rows, labels(rows))
        self.assertEqual({p["shared_voxels"] for p in pairs.values()}, {1335, 1731})
        self.assertTrue(all(p["reference_surface_fraction"] < .25 for p in pairs.values()))
        effective, merges = nested_core_merges(rows, accepted(rows), pairs, set(rows), set())
        self.assertEqual(set(merges), {"seat_a", "seat_b"})
        for plan in merges.values():
            self.assertEqual(plan["reference"], "large")
            self.assertTrue(plan["preserve_reference"])
            self.assertEqual(plan["observation_keys"], [])
        self.assertEqual(effective["large"]["category"], "sofa")
        self.assertEqual(rows, original)
        self.assertEqual(effective["seat_a"]["status"], "rejected")

    def test_cross_label_containment_80_boundary_reuses_distinct_verdict(self):
        large = grid(60, 20, 10)
        for shared in (799, 800, 810, 949, 950, 970):
            small = np.vstack((large[:shared], grid(1000-shared, 1, 1, (5., 0., 0.))))
            for poses in (1, 2):
                with self.subTest(shared=shared, poses=poses):
                    rows = {"large":candidate("large","sofa",large),
                            "small":candidate("small","chair",small,poses=poses)}
                    pairs = nested_core_pairs(rows, labels(rows))
                    _, merges = nested_core_merges(rows, accepted(rows), pairs, set(rows), set())
                    self.assertEqual("small" in merges, shared >= 800)
                    _, distinct_merges = nested_core_merges(rows, accepted(rows), pairs, set(rows),
                                                          {frozenset(("large","small"))})
                    self.assertFalse(distinct_merges)

    def test_cross_label_family_hint_and_reverse_containment_at_80(self):
        large = grid(60, 20, 10)
        small = np.vstack((large[:800], grid(200, 1, 1, (5., 0., 0.))))
        for small_category, large_category in (("chair", "office chair"),
                                               ("bar stool", "stool")):
            with self.subTest(small=small_category, large=large_category):
                rows = {"large":candidate("large",large_category,large),
                        "small":candidate("small",small_category,small)}
                pairs = nested_core_pairs(rows, labels(rows))
                self.assertIn("small", nested_core_merges(rows, accepted(rows), pairs, set(rows), set())[1])
                # No upper reverse-containment cap, even at 80% one-way.
                rows["large"] = candidate("large",large_category,large[:1400])
                pairs = nested_core_pairs(rows, labels(rows))
                self.assertTrue(pairs)
                self.assertIn("small", nested_core_merges(rows, accepted(rows), pairs, set(rows), set())[1])

    def test_same_label_nested_fragment_uses_one_way_80(self):
        large = grid(60, 20, 10)
        for shared in (799, 800, 900, 950):
            rows = {"large":candidate("large","chair",large),
                    "small":candidate("small","chair",np.vstack((large[:shared],grid(1000-shared,1,1,(5.,0.,0.)))))}
            pairs = nested_core_pairs(rows, labels(rows))
            self.assertEqual(bool(pairs), shared >= 800)

    def test_distinct_independent_surface_multiple_parents_and_unsafe_carrier(self):
        large = grid(60, 20, 10)
        small = np.vstack((large[:980], grid(20, 1, 1, (5., 0., 0.))))
        rows = {"large":candidate("large","sofa",large),
                "small":candidate("small","chair",small,poses=2)}
        def merges(trusted=None, distinct=()):
            return nested_core_merges(rows, accepted(rows), nested_core_pairs(rows, labels(rows)),
                                      set(rows) if trusted is None else trusted, set(distinct))[1]
        # Residual voxels no longer veto an otherwise eligible merge.
        self.assertIn("small", merges())
        rows["small"]["attributes"][1]["values"]["camera_xyz"] = [0.,0.,1.]
        self.assertIn("small", merges())
        self.assertFalse(merges(distinct=[frozenset(rows)]))
        self.assertFalse(merges(trusted={"small"}))
        rows["large"]["attributes"][0]["values"]["possible_reflection_hint"] = True
        self.assertFalse(merges())
        rows["large"]["attributes"][0]["values"].pop("possible_reflection_hint")
        rows["another"] = candidate("another","sofa",large)
        self.assertIn("small",merges())

    def test_tiny_same_label_fragment_and_incompatible_core_kept(self):
        large = grid(80, 20, 10)
        rows = {"chair":candidate("chair","chair",large),
                "fragment":candidate("fragment","chair",large[:100]),
                "pillow":candidate("pillow","pillow",large[:100]),
                "sink":candidate("sink","sink",large[-100:])}
        pairs = nested_core_pairs(rows,labels(rows))
        self.assertTrue(any(p["target"]=="pillow" and p["attachment"] for p in pairs.values()))
        effective, merges = nested_core_merges(rows,accepted(rows),pairs,set(rows),set())
        self.assertEqual(set(merges), {"fragment","pillow"})
        self.assertEqual(effective["sink"]["status"], "confirmed")
        self.assertEqual(effective["pillow"]["subordinate_of"], "chair")
        self.assertNotIn("duplicate_of",effective["pillow"])
        self.assertTrue(merges["pillow"]["preserve_reference"])

    def test_adjacent_chairs_do_not_merge_without_overlap_and_distinct_veto(self):
        from cognitive_vln.semantic.cross_category_review import geometry_identity_merges
        large=grid(40,20,15)
        rows={"chair_a":candidate("chair_a","chair",large,poses=2),
              "chair_b":candidate("chair_b","chair",large+[1.,0.,0.],poses=2),
              "loose_pillow":candidate("loose_pillow","pillow",grid(10,5,8,(3.,0.,0.)))}
        self.assertFalse(nested_core_pairs(rows,labels(rows)))
        # The residual check is removed from the ordinary merge gate too;
        # the explicit distinct-object decision is still authoritative.
        small=np.vstack((large[:1800],grid(30,1,1,(3.,0.,0.))))
        rows["seat"]=candidate("seat","chair",small,poses=2)
        pair={"target":"seat","reference":"chair_a","shared_voxels":1800,
              "target_voxels":1830,"reference_voxels":len(large),
              "target_surface_fraction":1800/1830,"reference_surface_fraction":1800/len(large),
              "same_category":True}
        _,merges=geometry_identity_merges(rows,accepted(rows),{"p":pair},set(rows),set())
        self.assertIn("seat",merges)
        self.assertFalse(geometry_identity_merges(rows,accepted(rows),{"p":pair},set(rows),
                          {frozenset(("seat","chair_a"))})[1])

    def test_recovery_cannot_suppress_existing_carrier(self):
        rows = self.fixture()
        pairs = nested_core_pairs(rows, labels(rows))
        _, merges = nested_core_merges(rows, accepted(rows), pairs, set(rows), set(),
                                     recovered={"large"})
        self.assertEqual(merges,{})
        _, merges = nested_core_merges(rows, accepted(rows), pairs, set(rows), set(),
                                     recovered={"seat_a"})
        self.assertIn("seat_a",merges)

    def test_only_horizontal_depth_is_a_hard_rejection(self):
        tabletop = candidate("decor","table",grid(38,8,18),poses=2)
        risk = landmark_shape_risk(tabletop,"table")
        self.assertIn("small_observed_vertical_span",{c["cue"] for c in risk["cues"]})
        self.assertIsNone(thickness_rejection(risk))
        good = candidate("table","table",grid(40,24,25),poses=2)
        self.assertIsNone(landmark_shape_risk(good,"table"))
        # A narrow oblique vertical surface should not acquire a fake depth
        # just because its world-axis box is wide in both X and Z.
        pts = grid(45,30,1)
        angle = np.pi/4
        pts[:,[0,2]] = pts[:,[0,2]] @ np.array([[np.cos(angle),-np.sin(angle)],
                                                [np.sin(angle),np.cos(angle)]])
        bench = candidate("bench","bench",pts,poses=2)
        self.assertIn("small_observed_horizontal_depth",{c["cue"] for c in landmark_shape_risk(bench,"bench")["cues"]})
        self.assertIsNone(shape_risk_from_cells("mirror",measured_cells(bench)))
        self.assertIsNone(shape_risk_from_cells("pillow",measured_cells(tabletop)))
        # Height alone still requires multiple viewpoints for a review cue.
        self.assertIsNone(landmark_shape_risk(candidate("one","table",grid(38,8,18)),"table"))

    def test_thickness_uses_the_measured_union_even_without_camera_positions(self):
        from cognitive_vln.pipeline.point_landmarks import POINT_MODE
        plane = grid(48, 20, 1)
        row = candidate("reflection", "sofa", plane)
        row["attributes"][0]["values"].pop("camera_xyz")
        rejection = thickness_rejection(landmark_shape_risk(row, "sofa"))
        self.assertEqual(rejection, {"reason": "small_observed_horizontal_depth",
                                    "measured_m": 0., "minimum_m": .20, "surface_voxels": 960})
        self.assertIsNone(thickness_rejection(landmark_shape_risk(row, "mirror")))
        self.assertIsNone(landmark_shape_risk(dict(row, localization_mode=POINT_MODE), "sofa"))
        self.assertIsNone(landmark_shape_risk(candidate("few", "sofa", plane[:47]), "sofa"))
        # Two individually flat sides can form one sufficiently deep object.
        other = candidate("side", "sofa", plane + [0., 0., .50])
        row["attributes"].extend(other["attributes"])
        self.assertIsNone(thickness_rejection(landmark_shape_risk(row, "sofa")))

    def test_expanded_core_geometry_policy_has_no_unclassified_labels(self):
        from cognitive_vln.mapping.landmark_tiers import CORE_OBJECTS, CORE_REVIEW_SUBTYPES, CORE_SEMANTIC_EXTRA
        from cognitive_vln.semantic.landmark_geometry import (
            _BULKY_MIN, _VERTICAL_MIN, _FLOOR_COVERINGS, _VARIABLE_SHAPES,
        )
        reviewed = set(CORE_OBJECTS) | CORE_REVIEW_SUBTYPES | CORE_SEMANTIC_EXTRA
        groups = [set(_BULKY_MIN), set(_VERTICAL_MIN), _FLOOR_COVERINGS, _VARIABLE_SHAPES]
        self.assertFalse(reviewed - set().union(*groups))
        self.assertEqual(sum(len(reviewed & g) for g in groups), len(reviewed))
        tiny = measured_cells(candidate("tiny", "treadmill", grid(60, 1, 1)))
        solid = measured_cells(candidate("solid", "treadmill", grid(40, 26, 24)))
        panel = measured_cells(candidate("panel", "painting", grid(22, 28, 1)))
        for label in reviewed & (set(_BULKY_MIN) | set(_VERTICAL_MIN)):
            with self.subTest(label=label):
                self.assertIsNotNone(shape_risk_from_cells(label, tiny))
                self.assertIsNone(shape_risk_from_cells(label, solid))
                if label in _VERTICAL_MIN:
                    self.assertIsNone(shape_risk_from_cells(label, panel))
        for label in _VARIABLE_SHAPES | {
                "locker", "christmas tree", "urn", "tapestry", "hammock", "easel", "unicycle"}:
            self.assertIsNone(shape_risk_from_cells(label, tiny), label)
        self.assertEqual(shape_risk_from_cells("ping pong table", tiny),
                         shape_risk_from_cells("table tennis table", tiny))
        self.assertEqual(shape_risk_from_cells("water dispenser", tiny),
                         shape_risk_from_cells("water cooler", tiny))

    def test_chandelier_and_fountain_compact_fragment_size_risks(self):
        for label in ("chandelier", "fountain"):
            with self.subTest(label=label):
                tiny = candidate("tiny", label, grid(4, 4, 4), poses=2)
                risk = landmark_shape_risk(tiny, label)
                self.assertIsNotNone(risk)
                cue = next(c for c in risk["cues"] if c["cue"] == "small_observed_horizontal_span")
                self.assertEqual(cue["review_below_m"], .20)
                compact = candidate("compact", label, grid(12, 7, 8), poses=2)
                self.assertIsNone(landmark_shape_risk(compact, label))

    def test_expanded_specific_bodies_preserve_subtype_and_distinct_objects(self):
        from cognitive_vln.semantic.landmark_geometry import _SPECIFIC_BODY_CARRIERS
        large = grid(40, 20, 12)
        small = large[:300]
        def run(small_label, large_label, points=small, poses=1, distinct=()):
            rows = {"a": candidate("a", small_label, points, poses=poses),
                    "b": candidate("b", large_label, large)}
            pairs = nested_core_pairs(rows, labels(rows))
            effective, merges = nested_core_merges(rows, accepted(rows), pairs, set(rows), set(distinct))
            self.assertEqual(effective["b"]["category"], large_label)
            return merges
        for parent, subtypes in _SPECIFIC_BODY_CARRIERS.items():
            for subtype in subtypes:
                with self.subTest(parent=parent, subtype=subtype):
                    self.assertIn("a", run(parent, subtype))
                    self.assertFalse(run(subtype, parent))
                    self.assertFalse(run(parent, subtype, distinct=[frozenset(("a", "b"))]))
        # Different physical appliances/fixtures, independent decorations and
        # fine-label siblings must not become disposable parts.
        for a, b in (("oven", "cabinet"), ("treadmill", "table tennis table"),
                     ("fire extinguisher", "cabinet"), ("wall clock", "picture"),
                     ("table lamp", "side table"), ("potted plant", "nightstand"),
                     ("clock", "table"), ("office chair", "rocking chair"),
                     ("nightstand", "side table"), ("vanity", "counter")):
            with self.subTest(small=a, large=b):
                self.assertFalse(run(a, b))
        self.assertFalse(run("chair", "office chair", small + [2., 0., 0.], poses=2))
        residual = np.vstack((large[:980], grid(20, 1, 1, (5., 0., 0.))))
        self.assertIn("a", run("chair", "office chair", residual, poses=2))
        self.assertIn("a", run("chair", "office chair", residual, poses=1))
        self.assertIn("a", run("pillow", "bunk bed"))

    def test_compatible_core_names_keep_fine_label_without_conflict(self):
        from cognitive_vln.semantic.landmark_geometry import hold_nested_category_conflicts
        from cognitive_vln.semantic.local_category_agreement import same_carrier_names, REVIEW_CLASSES
        self.assertEqual(len(REVIEW_CLASSES),240)
        self.assertTrue(same_carrier_names("chair","dining chair"))
        self.assertTrue(same_carrier_names("rug","bath mat"))
        self.assertFalse(same_carrier_names("sink","counter"))
        self.assertFalse(same_carrier_names("chair","sofa"))
        large=grid(60,20,10)
        for broad,fine in (("chair","dining chair"),("rug","bath mat")):
            with self.subTest(broad=broad,fine=fine):
                rows={"large":candidate("large",broad,large),
                      "small":candidate("small",fine,large[:500])}
                pairs=nested_core_pairs(rows, labels(rows))
                self.assertEqual(len(pairs),1)
                result,merges=nested_core_merges(rows,accepted(rows),pairs,set(rows),set())
                self.assertFalse(merges)  # Preserve the more informative label.
                held,retained=hold_nested_category_conflicts(result,pairs,set(),set(),recovered={"small"})
                self.assertFalse(held)
                self.assertIn("small",retained)
                self.assertEqual(result["small"]["category"],fine)
                self.assertEqual(result["small"]["status"],"confirmed")
                # In the other direction, the fine carrier can absorb the broad fragment.
                rows["large"]["category"],rows["small"]["category"]=fine,broad
                pairs=nested_core_pairs(rows, labels(rows))
                _,merges=nested_core_merges(rows,accepted(rows),pairs,set(rows),set())
                self.assertIn("small",merges)

    def test_unique_carrier_counts_only_eligible_options(self):
        large=grid(60,20,10)
        rows={"small":candidate("small","chair",large[:300]),
              "large":candidate("large","sofa",large),
              "unrelated":candidate("unrelated","counter",large)}
        pairs=nested_core_pairs(rows,labels(rows))
        _,merges=nested_core_merges(rows,accepted(rows),pairs,set(rows),set())
        self.assertEqual(merges["small"]["reference"],"large")

    def test_two_eligible_80_percent_carriers_suppress_once_without_copying(self):
        small=grid(1000,1,1)
        # Two individually eligible carriers; neither may suppress the other.
        rows={"a":candidate("a","chair",small),
              "b":candidate("b","sofa",np.vstack((small[:850],grid(1500,1,1,(0.,3.,0.))))),
              "c":candidate("c","sofa",np.vstack((small[:820],grid(1500,1,1,(0.,6.,0.)))))}
        original=deepcopy(rows)
        pairs=nested_core_pairs(rows,labels(rows))
        result,merges=nested_core_merges(rows,accepted(rows),pairs,set(rows),{frozenset(("b","c"))})
        self.assertEqual(set(merges),{"a"})
        self.assertEqual(merges["a"]["reference"],"b")
        self.assertEqual(merges["a"]["observation_keys"],[])
        self.assertEqual(result["b"]["status"],"confirmed")
        self.assertEqual(result["c"]["status"],"confirmed")
        self.assertEqual(rows,original)

    def test_unrelated_nested_names_still_require_resolution(self):
        from cognitive_vln.semantic.landmark_geometry import hold_nested_category_conflicts
        large=grid(60,20,10)
        rows={"small":candidate("small","sink",large[:300]),
              "large":candidate("large","counter",large)}
        pairs=nested_core_pairs(rows,labels(rows))
        result,merges=nested_core_merges(rows,accepted(rows),pairs,set(rows),set())
        self.assertFalse(merges)
        held,retained=hold_nested_category_conflicts(result,pairs,set(),set())
        self.assertIn("small",held)
        self.assertFalse(retained)
        # Existing independent visual confirmation is still respected.
        result=accepted(rows)
        held,_=hold_nested_category_conflicts(result,pairs,{frozenset(rows)},set())
        self.assertFalse(held)
        self.assertEqual(result["small"]["status"],"confirmed")

    def test_final_geometry_export_rechecks_all_surfaces_and_keeps_attachment_metadata(self):
        # Exercise the production nested geometry and final apply_labels path,
        # not the removed experimental group export.
        rows=self.fixture()
        middle=grid(65,19,10)[:12176][4000:4200]
        rows["pillow"]=candidate("pillow","pillow",middle,poses=2)
        original=deepcopy(rows)
        results=accepted(rows)
        pairs=nested_core_pairs(rows,labels(rows))
        verdicts,merges=nested_core_merges(rows,results,pairs,set(rows),set())
        self.assertEqual(set(merges),{"pillow","seat_a","seat_b"})
        self.assertTrue(all(p["preserve_reference"] and not p["observation_keys"]
                            for p in merges.values()))
        self.assertEqual(merges["pillow"]["relation"],"attachment")
        self.assertEqual(merges["seat_a"]["relation"],"identity")
        audit={"objects":verdicts,"local_verdicts":results,"identity_merges":merges,
               "model":"test"}
        exported=apply_labels({"instances":rows},audit)
        self.assertEqual(set(exported),{"large"})
        self.assertEqual(exported["large"]["subordinate_details"][0]["id"],"pillow")
        self.assertEqual(measured_cells(exported["large"]),measured_cells(rows["large"]))
        self.assertEqual(exported["large"]["position"],rows["large"]["position"])
        self.assertEqual(rows,original)

    def test_pipeline_routes_only_unconfirmed_shape_risk_and_eliminates_fragment_without_gpt(self):
        rows = self.fixture()
        for poses in (1, 2):
            eid = f"flat{poses}"
            rows[eid] = candidate(eid, "sofa", grid(48, 20, 1, (60.*poses,0.,0.)), poses=poses)
        rows["decor"] = candidate("decor","table",grid(38,8,18,(10.,0.,0.)),poses=2)
        rows["oven_bad"] = candidate("oven_bad", "oven", grid(38, 1, 18, (15.,0.,0.)), poses=2)
        rows["oven_good"] = candidate("oven_good", "oven", grid(30, 26, 8, (20.,0.,0.)), poses=2)
        for i, label in enumerate(("chandelier", "fountain")):
            rows[label + "_bad"] = candidate(label + "_bad", label,
                grid(4, 4, 4, (25. + 10*i, 0.,0.)), poses=2)
            rows[label + "_good"] = candidate(label + "_good", label,
                grid(12, 7, 8, (30. + 10*i, 0.,0.)), poses=2)
        risky = {"decor", "oven_bad", "chandelier_bad", "fountain_bad"}
        from cognitive_vln.sam31_detector import UNLABELED
        for r in rows.values():
            r["category"]=UNLABELED
            for o in r["attributes"]:
                o["values"]["category"]=UNLABELED
        seen = []
        class Local:
            def __init__(self,*a,**kw): self.meta={}
            def __enter__(self): return self
            def __exit__(self,*a): pass
            def call(self, req):
                self.assert_prompt(req)
                ctx=json.loads(req["prompt"][len(VALIDATION_PROMPT)+1:])
                return {"text":json.dumps({eid:checks(rows[eid]["attributes"][0]["values"]["proposal_hint"],
                                                     mask=None if eid=="decor" else True) for eid in ctx})}
            @staticmethod
            def assert_prompt(req):
                assert req["prompt"].startswith(VALIDATION_PROMPT)
        class Teacher:
            def __init__(self,*a,**kw):self.calls=0;self.cache_hits=0
            def json_request(self,prompt,ctx,images):
                self.calls+=1
                assert prompt==GPT_REPAIR_PROMPT
                seen.extend(ctx["entities"])
                assert set(ctx["entities"]) == {"decor"}
                for info in ctx["entities"].values():
                    assert info["geometry_shape_risks"]["cues"]
                return {"objects": {eid: {**verdict(info["allowed_refs"], "plant"), "remove_refs": {}}
                                    for eid, info in ctx["entities"].items()}}
            def accept_review(self,*a):pass
            def reject_review(self,*a):pass
        with TemporaryDirectory() as tmp:
            root=Path(tmp); photo=root/"photo.jpg"; Image.new("RGB",(128,128),"white").save(photo)
            cfg={"instance_labeling":{"strategy":"landmark","require_gpt_core_review":False,
                                      "landmark_gpt_review":True,"batch_size":4}}
            path=freeze_instances(rows,lambda _:photo,root,cfg,identity={},metadata={})
            audit=annotate_landmarks(path,root/"review",cfg,worker_factory=Local,teacher_factory=Teacher)
            self.assertEqual(audit["gpt_required_ids"], ["decor"])
            self.assertEqual(seen, ["decor"])
            self.assertIn("core_landmark_shape_risk", audit["gpt_required_reasons"]["decor"])
            for eid in risky - {"decor"}:
                self.assertIn(eid, audit["core_geometry_review"]["shape_risks"])
                self.assertTrue(audit["objects"][eid]["local_validation_passed"])
                self.assertFalse(audit["objects"][eid]["requires_external_review"])
            self.assertEqual(set(audit["core_geometry_review"]["pre_gpt_nested_merges"]),{"seat_a","seat_b"})
            final=apply_labels(load_frozen(path),audit)
            self.assertEqual(set(audit["core_geometry_review"]["thickness_rejections"]), {"flat1", "flat2"})
            for eid in ("flat1", "flat2"):
                self.assertEqual(audit["objects"][eid]["status"], "rejected")
                self.assertNotIn(eid, audit["unresolved"])
            self.assertEqual(set(final), set(rows) - {"seat_a", "seat_b", "flat1", "flat2"})
            for label in ("oven", "chandelier", "fountain"):
                self.assertEqual(final[label + "_good"]["category"], label)
            self.assertEqual(final["large"]["category"],"sofa")
            self.assertEqual(final["decor"]["category"],"plant")
            self.assertEqual(measured_cells(final["large"]),measured_cells(rows["large"]))

