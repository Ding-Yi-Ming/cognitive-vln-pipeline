"""Pure CPU regression tests for current detector vocabulary and RGB-D association."""
import unittest

from cognitive_vln.pipeline.world import World
from cognitive_vln.mapping.object_vocabulary import (
    BASE_OBJECTS, LEGACY_BASE_OBJECTS, KNOWN_OBJECTS, LEGACY_KNOWN_OBJECTS,
    COARSE_BASE_OBJECTS, mentioned_object_categories, object_category, filter_detections,
    object_category_relation, object_prompt_audit, prompt_vocabulary,
    PREVIOUS_BASE_OBJECTS, detector_prompt_candidates, OFFICIAL_OBJECTS,
    CORE_OBJECTS, DETAIL_OBJECTS, VOCABULARY_TIERS, detector_request,
)
from cognitive_vln.pipeline.object_fusion import detector_status


class DirectedFusionTests(unittest.TestCase):
    def test_directed_small_masks_remain_raw_until_graph_fusion(self):
        from cognitive_vln.sam31_detector import UNLABELED
        from cognitive_vln.pipeline.mask_graph_fusion import consolidate_mask_graph
        from cognitive_vln.pipeline.surface_voxels import FIELD, encode_surface
        world=World("test", {"cell_m":.1,"floor_bin_m":.5}, {"radius_m":.1})
        def add(ref, label, x):
            center=[x,0.,0.]
            points=[[x+i*.05+.012,j*.05+.012,0.] for i in range(3) for j in range(4)]
            obs={"landmark_proposal":True,"discovery_category":label,"proposal_hint":label,
                 "proposal_source":"text","center_xyz":center,"bounds_xyz":[[x-.05,-.05,-.01],[x+.05,.05,.01]],
                 "depth_supported_pixels":25,"mask_pixels":30,"camera_xyz":[0.,0.,1.],
                 FIELD:encode_surface(points)}
            return world.entity(UNLABELED,"landmark",ref,center,"sam31_rgbd",.9,obs)
        first=add("a:front","light switch",0.)
        same=add("b:front","light switch",.002)
        other=add("c:front","light switch",.20)
        conflict=add("d:front","electrical outlet",0.)
        self.assertEqual(len({first,same,other,conflict}),4)
        audit=consolidate_mask_graph(world.entities,world.object_policy)
        self.assertEqual(audit["after"],3)
        self.assertIn(other,world.entities)
        self.assertIn(conflict,world.entities)
        self.assertEqual(len(world.entities[first]["attributes"]),2)

class VocabularyTests(unittest.TestCase):
    def test_fixed_landmark_tiers_partition_full_vocabulary(self):
        self.assertEqual(len(CORE_OBJECTS), 45)
        self.assertEqual(len(DETAIL_OBJECTS), 195)
        self.assertEqual(set(CORE_OBJECTS) | set(DETAIL_OBJECTS), set(BASE_OBJECTS))
        self.assertFalse(set(CORE_OBJECTS) & set(DETAIL_OBJECTS))
        self.assertTrue({"table","chair","sofa","bed","sink","cabinet","stool",
                         "bar stool","coffee table","dining table","sign","vase","flower"} <= set(CORE_OBJECTS))
        self.assertFalse({"floor","wall","stairs","door","kitchen","bathroom","bedroom","living room",
                          "toothbrush","facial tissue holder"} & set(CORE_OBJECTS))
        for region in ("kitchen","bathroom","bedroom","living room","shower room","dining room"):
            self.assertIsNone(object_category(region))
            self.assertNotIn(region, BASE_OBJECTS)
        for tier, labels in VOCABULARY_TIERS.items():
            prompts = prompt_vocabulary({"detector_vocabulary_tier":tier}, [], {})
            self.assertEqual(prompts, list(labels))
            self.assertEqual(detector_request("image.png","yoloe-26s-seg.pt",prompts)["classes"],list(labels))
            audit = object_prompt_audit(prompts)
            self.assertEqual(audit["vocabulary_tier"],tier)
            self.assertEqual(audit["non_official_count"],0)
        self.assertEqual(prompt_vocabulary({},[],{}),list(BASE_OBJECTS))
        for mapping in (
            {"detector_vocabulary_tier":"unknown"},
            {"detector_vocabulary_tier":[]},
            {"detector_vocabulary_tier":"core","detector_classes":["chair"]},
            {"detector_vocabulary_tier":"core","detector_expand_observed_cues":True},
            {"detector_vocabulary_tier":"detail","detector_weights":"yoloe-11s-seg-pf.pt"},
        ):
            with self.assertRaises(ValueError):
                prompt_vocabulary(mapping,[],{})

    def test_core_covers_r2r_training_top_30_families(self):
        import csv
        from pathlib import Path
        from cognitive_vln.mapping.landmark_tiers import CORE_LANDMARK_FAMILIES
        with (Path(__file__).resolve().parents[1] / "docs/object_vocabulary_stats.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            rows = sorted(csv.DictReader(f),
                          key=lambda row: (-int(row["r2r_ce_train"]), row["canonical_prompt"]))
        top_30 = {row["canonical_prompt"] for row in rows[:30]}
        self.assertTrue(top_30 <= dict(CORE_LANDMARK_FAMILIES).keys())
        self.assertEqual(dict(CORE_LANDMARK_FAMILIES)["flowers"], ("flower",))

    def test_landmark_rebuild_cli_uses_full_vocabulary_and_preserves_capture_settings(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from cognitive_vln import cli
        from cognitive_vln.io import read_json, write_json
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            capture = root / "capture"
            capture.mkdir()
            config = read_json("configs/main.json")
            config["mapping"]["cell_m"] = .17
            write_json(capture / "config.json",config)
            cli.write_json(capture/"capture.json", {"code_revision":cli.code_revision(),"exploration_policy_version":cli.POLICY_VERSION})
            out = root / "core"
            with patch.object(cli.build,"main") as build, patch.object(cli.review,"main") as review:
                cli.main(["rebuild-map","--capture",str(capture),"--output",str(out),"--vocabulary-tier","core"])
            self.assertEqual(read_json(capture/"config.json"),config)
            effective = read_json(out/"rebuild_config.json")
            self.assertEqual(effective["mapping"]["cell_m"],.17)
            self.assertEqual(effective["mapping"]["detector_vocabulary_tier"],"full")
            self.assertEqual(prompt_vocabulary(effective["mapping"],[],{}),list(BASE_OBJECTS))
            build.assert_called_once()
            review.assert_called_once()

    def test_all_previous_language_forms(self):
        self.assertEqual(len(LEGACY_BASE_OBJECTS), 212)
        self.assertEqual(len(COARSE_BASE_OBJECTS), 187)
        self.assertEqual(len(PREVIOUS_BASE_OBJECTS), 247)
        self.assertEqual(len(BASE_OBJECTS), 240)
        self.assertTrue(LEGACY_KNOWN_OBJECTS.keys() <= KNOWN_OBJECTS.keys())
        self.assertEqual(len(KNOWN_OBJECTS), 1668)
        self.assertEqual(sum(bool(detector_prompt_candidates(f)) for f in LEGACY_KNOWN_OBJECTS), 1574)
        # TV stands are not cabinet synonyms; preserve the language form,
        # without forcing a wrong official cabinet detector prompt.
        self.assertEqual(object_category("tv stands"),"tv stand")
        self.assertEqual(detector_prompt_candidates("tv stand"),[])
        for form in LEGACY_KNOWN_OBJECTS:
            sentence = "Walk past the " + form + " and turn left."
            old = list(mentioned_object_categories(sentence, legacy=True))
            new = list(mentioned_object_categories(sentence))
            self.assertTrue(not old or new, form)

    def test_visual_categories_and_structure(self):
        for term, category in [("crib","crib"), ("stools","stool"),
                               ("backpack","backpack"), ("mailbox","mailbox"),
                               ("barstool","bar stool"), ("blue armchair","armchair"),
                               ("wall clock","wall clock"), ("dark coffee table","coffee table"),
                               ("bathroom cabinet","cabinet"), ("guitar case","box")]:
            self.assertEqual(object_category(term), category)
        raw = {"detections": [{"category": x} for x in
                              ("floor","wall","door","stairs","bedroom","rug","runner carpet","backpack")]}
        active, excluded = filter_detections(raw, BASE_OBJECTS)
        self.assertEqual([o["category"] for o in active["detections"]], ["runner carpet","backpack"])
        self.assertEqual(len(excluded), 6)
        self.assertNotIn("raw_category", active["detections"][1])


    def test_exact_reference_labels_and_provenance(self):
        self.assertEqual(len(set(BASE_OBJECTS)), len(BASE_OBJECTS))
        self.assertEqual(prompt_vocabulary({}, [], {}), list(BASE_OBJECTS))
        self.assertTrue(all(object_category(c) == c for c in BASE_OBJECTS))
        audit = object_prompt_audit(BASE_OBJECTS)
        self.assertEqual(audit["yolo_reference_count"], len(BASE_OBJECTS))
        self.assertEqual(audit["non_official_count"], 0)
        self.assertEqual(audit["unindexed_labels"], [])
        self.assertTrue(all(set(sources) <= {"RAM","LVIS","COCO"} and sources
                            for sources in audit["label_sources"].values()))
        self.assertIn("RAM", audit["label_sources"]["stool"])
        self.assertIn("LVIS", audit["label_sources"]["coffee table"])
        self.assertIn("COCO", audit["label_sources"]["potted plant"])
        labels = ["stool", "bar stool", "armchair", "chandelier", "coffee table", "chair"]
        active, excluded = filter_detections({"detections": [{"category": c} for c in labels]}, BASE_OBJECTS)
        self.assertEqual([r["category"] for r in active["detections"]], labels)
        self.assertFalse(excluded)

    def test_family_is_a_hint_never_identity(self):
        self.assertEqual(object_category_relation("arm chair", "armchair"), "exact")
        self.assertEqual(object_category_relation("chair", "armchair"), "family_hint")
        self.assertEqual(object_category_relation("bar stools", "chair"), "family_hint")
        self.assertIsNone(object_category_relation("coffee table", "dining table"))
        self.assertIsNone(object_category_relation("bench", "stool"))
        from cognitive_vln.semantic.task_query import query, matches_target, retrieve
        from types import SimpleNamespace
        target = query({"kind":"object", "category":"coffee table"})
        broad = {"category":"table", "targets":[]}
        exact = {"category":"coffee table", "targets":[]}
        other = {"category":"dining table", "targets":[]}
        self.assertFalse(matches_target(target, broad))
        self.assertTrue(matches_target(target, broad, relaxed=True))
        self.assertTrue(matches_target(target, exact))
        self.assertFalse(matches_target(target, other, relaxed=True))
        rows = retrieve(SimpleNamespace(regions={}, entities={"a":broad,"b":exact,"c":other}), [target])[0]["matches"]
        self.assertEqual([(r["entity"],r["match"]) for r in rows],
                         [("b","attribute_and_region_match"),("a","category_family_hint")])

    def test_explicit_prompt_obeys_official_allowlist(self):
        labels = ["cabinet", "coffee table", "facial tissue holder"]
        self.assertEqual(prompt_vocabulary({"detector_classes": ["kitchen cabinet", *labels,
                        "tissue box", "wall"]}, [], {}), labels)
        for name in ("air fryer","floor lamp","power strip","madeup object"):
            with self.assertRaisesRegex(ValueError, "unverified"):
                prompt_vocabulary({"detector_classes": ["chair",name]}, [], {})
        raw = {"detections": [{"category": c} for c in labels]}
        active, excluded = filter_detections(raw, labels)
        self.assertEqual(active, raw)
        self.assertFalse(excluded)

    def test_language_only_terms_and_family_candidates_are_not_prompts(self):
        for label in ("air fryer","power strip","doorbell","floor lamp","rug","coffee grinder"):
            self.assertNotIn(label, OFFICIAL_OBJECTS)
            self.assertIsNotNone(object_category(label))
        self.assertEqual(detector_prompt_candidates("air fryer"), [])
        self.assertEqual(detector_prompt_candidates("tissue box"), ["facial tissue holder"])
        self.assertEqual(detector_prompt_candidates("coffee grinder"), ["grinder"])
        self.assertEqual(object_category_relation("coffee grinder","grinder"), "family_hint")
        self.assertEqual(object_category_relation("tissue box","facial tissue holder"), "exact")
        self.assertEqual(detector_prompt_candidates("floor lamp"), ["lamp"])
        self.assertIn("runner carpet", detector_prompt_candidates("rug"))
        frames = {"f":{"views":{"front":{}}}}
        traces = [{"decisions":[{"frame":"f","choice":{"cues":{"front":["air fryer","floor lamp","tissue box","guitar"]}}}]}]
        prompts = prompt_vocabulary({"detector_classes":["chair"],"detector_expand_observed_cues":True},traces,frames)
        self.assertEqual(prompts, ["chair","facial tissue holder","guitar"])
        from cognitive_vln.semantic.embedding_search import index_rows
        rows = index_rows({"semantic":{"regions":{},"entities":{}}}, ["lamp","grinder"])
        self.assertTrue(any(r["text"]=="floor lamp" and r["query"]["category"]=="floor lamp"
                            and r["source"]=="language_family_hint" for r in rows))
        self.assertFalse(any(r["text"]=="air fryer" for r in rows))


class InstanceTests(unittest.TestCase):
    def setUp(self):
        self.world = World("test", {"cell_m": .1, "floor_bin_m": .5}, {"radius_m": .1})

    def add(self, frame, category, confidence, camera, x=0., size=.4, depth=90):
        pos = [x, 1., 0.]
        half = size/2
        return self.world.entity(category,"landmark",frame,pos,"yoloe_rgbd",confidence,
            {"center_xyz":pos, "bounds_xyz":[[x-half,1.-half,-half],[x+half,1.+half,half]],
             "camera_xyz":camera, "depth_supported_pixels":depth, "mask_pixels":100})

    def test_cross_category_same_object_and_consensus(self):
        first = self.add("f0","mirror",.95,[0,1,2])
        self.assertEqual(first,self.add("f1","picture",.75,[2,1,0],x=.01))
        self.assertEqual(first,self.add("f2","picture",.75,[-2,1,0],x=.01))
        self.assertEqual(first,self.add("f3","picture",.75,[0,1,-2],x=.01))
        row = self.world.entities[first]
        self.assertEqual(len(self.world.entities),1)
        self.assertEqual(row["category"],"picture")
        self.assertAlmostEqual(row["confidence"],.75)
        self.assertEqual(row["detector_evidence"]["max_confidence"],.95)
        self.assertEqual(row["detector_evidence"]["observed_labels"],["mirror","picture"])
        self.assertEqual(detector_status(row["detector_evidence"]),"unconfirmed_detection")
        self.assertEqual(row["detector_evidence"]["severe_conflicts"], ["mirror"])

    def test_nested_or_separate_geometry_not_fused_across_classes(self):
        a = self.add("f0","table",.8,[0,1,2],size=1.)
        b = self.add("f1","cup",.8,[2,1,0],size=.1)
        c = self.add("f2","chair",.8,[2,1,0],x=1.)
        self.assertEqual(len({a,b,c}),3)

    def test_same_frame_keeps_distinct_instances(self):
        a = self.add("f0","chair",.8,[0,1,2],size=.2)
        b = self.add("f0","chair",.7,[0,1,2],x=.12,size=.2)
        self.assertNotEqual(a,b)
        self.assertEqual(self.add("f1","chair",.7,[2,1,0],x=.12,size=.2),b)

    def test_repeated_views_are_not_independent(self):
        first = self.add("f0","mirror",.95,[0,1,2])
        for i in range(1,7):
            self.assertEqual(first,self.add("f"+str(i),"mirror",.95,[.01*i,1,2]))
        evidence = self.world.entities[first]["detector_evidence"]
        self.assertEqual(evidence["independent_winner_views"],1)
        self.assertEqual(evidence["tier"],"candidate")

    def test_higher_risk_low_confidence_retained(self):
        first = self.add("f0","curtain",.55,[0,1,2])
        self.assertEqual(first,self.add("f1","curtain",.55,[2,1,0]))
        evidence = self.world.entities[first]["detector_evidence"]
        self.assertIn("low_confidence",evidence["reasons"])
        self.assertEqual(evidence["tier"],"candidate")

    def test_bad_depth_does_not_merge_conflicting_labels(self):
        a = self.add("f0","picture",.9,[0,1,2],depth=10)
        b = self.add("f1","mirror",.9,[2,1,0],depth=10)
        self.assertNotEqual(a,b)
        self.assertIn("insufficient_depth_support",self.world.entities[a]["detector_evidence"]["reasons"])



if __name__ == "__main__":
    unittest.main()

