"""Test verified near landing generation, fallback trust and sparse hierarchy."""
import unittest
from copy import deepcopy
from math import dist
from types import SimpleNamespace

import numpy as np

from cognitive_vln.mapping.coverage import assert_connected_graph
from cognitive_vln.mapping.geometry import Floor
from cognitive_vln.mapping.landmark_tiers import CORE_OBJECTS
from cognitive_vln.mapping.object_vocabulary import BASE_OBJECTS, known_object_category
from cognitive_vln.mapping.semantic import decision_graph, refresh_dimensions
from cognitive_vln.pipeline.surface_voxels import GRAPH_FIELD, GRAPH_VOXEL_M, encode_surface
from cognitive_vln.semantic.approach_refine import refine_object_approaches, navigation_attachment_candidates
from cognitive_vln.semantic.entity_proximity import prefer_closer_verified_bindings
from cognitive_vln.semantic.large_physical_approaches import matching_surface_parts, physical_landings, PHYSICAL_STATUS
from cognitive_vln.semantic.ordered_retrieval import instruction_mentions
from cognitive_vln.semantic.map_only_policy import query_anchors
from cognitive_vln.semantic.navigation_attachment_policy import DETAIL_CARRIERS, CARRIER_CATEGORIES


class Observer:
    def __init__(self, pose, visible=False):
        self.p = pose
        self.visible = visible

    def pose(self, ref):
        return self.p

    def depth_visible_at(self, ref, point, position):
        return self.visible


def fixture():
    nav = np.ones((30, 3), dtype=bool)
    f = Floor(0, 0., .1, (0, 0), nav.copy(), ~nav,
              np.ones_like(nav, dtype=float), nav)
    f.links = {tuple(sorted((p, q))) for p in np.ndindex(nav.shape)
               for q in ((p[0]+1, p[1]), (p[0], p[1]+1)) if f.contains(q)}
    nodes = {n: dict(position=f.xyz(c), cell=list(c), floor=0, regions=["r"],
                     clearance_m=1., adjacent=[], roles=["transit"], entities=[])
             for n, c in (("g00000", (0, 1)), ("g00001", (5, 1)))}
    edges = {}
    for a, b in (("g00000", "g00001"), ("g00001", "g00000")):
        key = a+">"+b
        nodes[a]["adjacent"].append(key)
        path = [nodes[a]["position"], nodes[b]["position"]]
        edges[key] = {"from": a, "to": b, "path": path, "length_m": dist(*path), "clearance_m": 1.}
    obj = dict(category="sink", position=[2.45, .8, .15], status="confirmed",
               targets=[{"node": "g00001", "kind": "near_landmark"}],
               views=[{"node": "g00001", "frame": "f:front"}], threshold=None)
    data = dict(source={}, geometry=dict(nodes=nodes, edges=edges),
                semantic=dict(entities={"a": obj}, regions={"r": {"floor": 0,
                    "cells": np.argwhere(nav).tolist(), "nodes": list(nodes), "anchors": ["g00000"]}},
                    region_groups={"suite": {"leaf_regions": ["r"], "nodes": list(nodes)}}))
    return data, f, obj


def attachment_fixture():
    data, f, parent = fixture()
    points = [[2.451 + i * .025, .801 + j * .025, .151]
              for i in range(12) for j in range(10)]
    child = deepcopy(parent)
    for obj, category, ref, surface in (
            (parent, "chair", "chair:front", points),
            (child, "cushion", "cushion:front", points[:40])):
        obj.update(category=category, name=category, region="r",
                   views=[{"node": "g00001", "frame": ref}], evidence_refs=[ref],
                   detections=[{"frame": ref, "values": {GRAPH_FIELD: encode_surface(surface, GRAPH_VOXEL_M)}}])
    child["position"] = [2.48, .8, .15]
    child["aliases"] = ["gold cushions"]
    data["semantic"]["entities"]["b"] = child
    return data, f, parent, child


class DetailObserver:
    def __init__(self, floor, visible=True):
        self.floor = floor
        self.visible = visible

    def pose(self, ref):
        return self.floor.xyz((16 if ref == "chair:front" else 17, 1))

    def depth_visible_at(self, ref, point, position):
        return (self.visible and ref == "cushion:front"
                and dist(point, self.pose("chair:front")) < .001)


class SharedLandmarkApproaches(unittest.TestCase):
    def test_expanded_policy_uses_exact_vocabulary_and_preserves_independent_landmarks(self):
        self.assertLessEqual(set(DETAIL_CARRIERS) | CARRIER_CATEGORIES, set(BASE_OBJECTS))
        self.assertEqual(set(DETAIL_CARRIERS) & set(CORE_OBJECTS),
                         {"picture", "plant", "television", "lamp", "sculpture",
                          "vase", "flower", "sink", "stove", "clock"})
        self.assertTrue(all(child not in carriers for child, carriers in DETAIL_CARRIERS.items()))
        self.assertTrue(all(known_object_category(c, strip_modifiers=False) == c
                            for c in set(DETAIL_CARRIERS) | CARRIER_CATEGORIES))
        for independent in ("chair", "bed", "sofa", "table", "cabinet", "mirror", "sign",
                            "toilet", "shower", "refrigerator", "fire extinguisher", "runner carpet"):
            self.assertNotIn(independent, DETAIL_CARRIERS)

    def test_expanded_semantic_pairs_require_real_geometry(self):
        positives = (
            ("vase", "dining table"), ("table lamp", "nightstand"), ("lamp", "table"),
            ("television", "cabinet"), ("picture frame", "side table"), ("flower", "vase"),
            ("keyboard", "desk"), ("book", "bookshelf"), ("cup", "counter"),
            ("pot", "stove"), ("microwave", "counter"), ("faucet", "sink"),
            ("soap dispenser", "vanity"), ("shower head", "shower"), ("towel", "towel rack"),
            ("clothing", "wardrobe"), ("blanket", "bunk bed"), ("ball", "pool table"),
        )
        negatives = (("vase", "chair"), ("picture", "sofa"), ("lamp", "bed"),
                     ("stove", "vanity"), ("chair", "table"), ("mirror", "sink"),
                     ("table", "coffee table"), ("sign", "cabinet"),
                     ("refrigerator", "counter"), ("rug", "bed"), ("toilet", "sink"))
        for child_category, parent_category in positives + negatives:
            with self.subTest(child=child_category, parent=parent_category):
                data, floor, parent, child = attachment_fixture()
                parent["category"] = parent_category
                child["category"] = child_category
                entities, regions = data["semantic"]["entities"], data["semantic"]["regions"]
                links = navigation_attachment_candidates(entities, regions)
                self.assertEqual("b" in links, (child_category, parent_category) in positives)
                if "b" in links:
                    self.assertEqual(links["b"]["parent_entity"], "a")
                # Same category pair but spatially unrelated objects must never bind.
                child["detections"][0]["values"][GRAPH_FIELD] = encode_surface(
                    [[10.001+i*.025, .801, .151] for i in range(40)], GRAPH_VOXEL_M)
                self.assertEqual(navigation_attachment_candidates(entities, regions), {})

    def test_core_detail_shares_node_without_losing_core_semantics(self):
        data, floor, parent, child = attachment_fixture()
        parent.update(category="table", name="table")
        child.update(category="vase", name="vase", aliases=[])
        refine_object_approaches(data, [floor], DetailObserver(floor))
        shared = parent["anchor"]
        self.assertEqual(shared, child["anchor"])
        nodes, edges, entities = data["geometry"]["nodes"], data["geometry"]["edges"], data["semantic"]["entities"]
        refresh_dimensions(nodes, edges, entities)
        high = decision_graph(nodes, edges, entities, core_landmarks=True,
                              region_anchors={"r": ["g00000"]})
        self.assertEqual(parent["decision_anchor"], shared)
        self.assertEqual(child["decision_anchor"], shared)
        self.assertEqual(child["navigation_role"], "global_landmark")
        self.assertEqual(instruction_mentions("Wait by the vase.", entities)[0]["objects"], ["b"])
        assert_connected_graph(nodes, edges, high)

    def test_multilevel_carriers_are_processed_before_dependents(self):
        data, floor, root, middle = attachment_fixture()
        leaf = deepcopy(middle)
        # Disjoint height layers: pot is measurably supported by the stove
        # but not the counter itself, so each relation is uniquely justified.
        for obj, kind, height, nx, nz in (
                (root, "counter", .751, 12, 10),
                (middle, "stove", .801, 8, 8),
                (leaf, "pot", .851, 5, 5)):
            obj.update(category=kind, name=kind, aliases=[])
            obj["detections"][0]["values"][GRAPH_FIELD] = encode_surface(
                [[2.451+i*.025, height, .151+j*.025] for i in range(nx) for j in range(nz)], GRAPH_VOXEL_M)
        data["semantic"]["entities"] = {"z": root, "y": middle, "a": leaf}
        links = navigation_attachment_candidates(data["semantic"]["entities"], data["semantic"]["regions"])
        self.assertEqual({e: row["parent_entity"] for e, row in links.items()}, {"a": "y", "y": "z"})
        refine_object_approaches(data, [floor], Observer(floor.xyz((16, 1)), True))
        self.assertEqual(root["anchor"], middle["anchor"])
        self.assertEqual(root["anchor"], leaf["anchor"])
        self.assertEqual(middle["navigation_attachment"]["parent_entity"], "z")
        self.assertEqual(leaf["navigation_attachment"]["parent_entity"], "y")
        self.assertEqual(len(data["geometry"]["nodes"]), 3)
        prefer_closer_verified_bindings(data["geometry"]["nodes"], data["geometry"]["edges"],
                                       data["semantic"]["entities"], set())
        self.assertEqual(root["anchor"], leaf["anchor"])
        self.assertIn("navigation_attachment", leaf)

    def test_share_primary_and_retain_child_identity(self):
        data, floor, parent, child = attachment_fixture()
        before = deepcopy(child)
        refine_object_approaches(data, [floor], DetailObserver(floor))
        self.assertEqual(parent["anchor"], child["anchor"])
        self.assertEqual(len(data["geometry"]["nodes"]), 3)
        link = child["navigation_attachment"]
        self.assertEqual(link["parent_entity"], "a")
        self.assertEqual(link["detail_surface_fraction"], 1.)
        self.assertEqual(link["evidence_ref"], "cushion:front")
        self.assertEqual(child["targets"][0]["visibility_method"], "rgbd_sightline")
        for field in ("category", "name", "position", "detections", "evidence_refs"):
            self.assertEqual(child[field], before[field])
        self.assertEqual(instruction_mentions("Wait by gold cushions.", data["semantic"]["entities"])[0]["objects"], ["b"])
        # The explicit detail mention retrieves the real shared landing, not
        # a semantic alias that incorrectly substitutes the parent's label.
        planner = SimpleNamespace(entities=data["semantic"]["entities"],
            regions={"r": {"category": "living room", "anchors": ["g00000"]}},
            layered_landmarks=True, decision_targets={child["anchor"]: [("b", "near_landmark")]})
        self.assertEqual(query_anchors(planner, "Wait by gold cushions."), ({"r"}, {parent["anchor"]}))
        self.assertEqual(planner.target_retrieval["mentions"][0]["objects"], ["b"])
        self.assertEqual(data["semantic_observation_audit"]["navigation_attachments"]["shared_count"], 1)
        assert_connected_graph(data["geometry"]["nodes"], data["geometry"]["edges"])

    def test_no_child_visibility_falls_back_to_own_landing(self):
        data, floor, parent, child = attachment_fixture()
        refine_object_approaches(data, [floor], DetailObserver(floor, False))
        self.assertNotEqual(parent["anchor"], child["anchor"])
        self.assertNotIn("navigation_attachment", child)
        self.assertEqual(child["targets"][0]["visibility_method"], "registered_observation")
        self.assertEqual(len(data["geometry"]["nodes"]), 4)
        self.assertEqual(data["semantic_observation_audit"]["navigation_attachments"]["retained_independent_count"], 1)

    def test_disjoint_masks_require_measured_support_below_detail(self):
        data, floor, parent, child = attachment_fixture()
        for obj, points in (
                (parent, [[2.451+i*.025, .751, .151+j*.025] for i in range(12) for j in range(10)]),
                (child, [[2.451+i*.025, .801, .151+j*.025] for i in range(5) for j in range(5)])):
            obj["detections"][0]["values"][GRAPH_FIELD] = encode_surface(points, GRAPH_VOXEL_M)
        entities, regions = data["semantic"]["entities"], data["semantic"]["regions"]
        link = navigation_attachment_candidates(entities, regions)["b"]
        self.assertEqual(link["geometry_method"], "measured_support")
        self.assertEqual(link["shared_voxels"], 0)
        self.assertEqual(link["supported_columns"], 25)
        refine_object_approaches(data, [floor], DetailObserver(floor))
        self.assertEqual(child["anchor"], parent["anchor"])
        self.assertEqual(child["navigation_attachment"]["geometry_method"], "measured_support")
        # An object floating well above the chair or below it doesn't qualify.
        for height in (.951, .701):
            child["detections"][0]["values"][GRAPH_FIELD] = encode_surface(
                [[2.451+i*.025, height, .151+j*.025] for i in range(5) for j in range(5)], GRAPH_VOXEL_M)
            self.assertEqual(navigation_attachment_candidates(entities, regions), {})

    def test_only_unique_trusted_same_room_measured_carrier(self):
        for scenario in ("second_carrier", "different_room", "reflection", "uncertain", "vase", "second_chair", "low_overlap"):
            with self.subTest(scenario=scenario):
                data, floor, parent, child = attachment_fixture()
                entities, regions = data["semantic"]["entities"], data["semantic"]["regions"]
                if scenario == "second_carrier":
                    entities["c"] = deepcopy(parent)
                elif scenario == "different_room":
                    regions["other"] = {"floor": 0}
                    child["region"] = "other"
                elif scenario == "reflection":
                    child["detections"][0]["values"]["possible_reflection_hint"] = True
                elif scenario == "uncertain":
                    child["status"] = "uncertain"
                elif scenario == "vase":
                    child["category"] = "vase"
                elif scenario == "second_chair":
                    child["category"] = "chair"
                elif scenario == "low_overlap":
                    child["detections"][0]["values"][GRAPH_FIELD] = encode_surface(
                        [[5.001 + i*.025, .801, .151] for i in range(40)], GRAPH_VOXEL_M)
                self.assertEqual(navigation_attachment_candidates(entities, regions), {})

    def test_shared_primary_survives_closer_alternative_and_invalidates(self):
        data, floor, parent, child = attachment_fixture()
        # A previous independently verified child landing must be retained.
        nodes, edges = data["geometry"]["nodes"], data["geometry"]["edges"]
        refine_object_approaches(data, [floor], DetailObserver(floor, False))
        previous = child["anchor"]
        refine_object_approaches(data, [floor], DetailObserver(floor))
        shared = child["anchor"]
        self.assertEqual(shared, parent["anchor"])
        self.assertNotEqual(previous, shared)
        self.assertIn(previous, [t["node"] for t in child["targets"]])
        prefer_closer_verified_bindings(nodes, edges, data["semantic"]["entities"], set())
        self.assertEqual(child["anchor"], shared)
        self.assertIn("navigation_attachment", child)
        parent["status"] = "rejected"
        prefer_closer_verified_bindings(nodes, edges, data["semantic"]["entities"], set())
        self.assertNotIn("navigation_attachment", child)
        self.assertEqual(child["anchor"], previous)


class PhysicalApproaches(unittest.TestCase):
    def large_fixture(self):
        data, f, obj = fixture()
        obj.update(category="sofa", region="r", position=[1.2, .8, .15],
                   views=[], evidence_refs=[])
        points = [[float(x), .8, .15] for x in np.arange(.2, 2.01, .025)]
        obj["detections"] = [{"frame": "f:front", "values": {
            "bounds_xyz": [[.2, .8, .15], [2., .8, .15]],
            GRAPH_FIELD: encode_surface(points, GRAPH_VOXEL_M)}}]
        obj["targets"] = [{"node": "g00001", "kind": "near_landmark",
                           "approach_role": "primary", "status": "observation_supported_landing"}]
        obj["anchor"] = "g00001"
        return data, f, obj

    def test_physical_candidate_pool_keeps_same_direction_fallback_until_export(self):
        data, f, obj = self.large_fixture()
        before_nodes = set(data["geometry"]["nodes"])
        refine_object_approaches(data, [f], Observer(f.xyz((25, 1)), False))
        self.assertEqual(obj["anchor"], "g00001")
        self.assertEqual(set(data["geometry"]["nodes"]), before_nodes)
        new = [t for t in obj["targets"] if t.get("status") == PHYSICAL_STATUS]
        self.assertEqual([t["node"] for t in new], ["g00000"])
        self.assertEqual(new[0]["approach_role"], "alternative")
        self.assertEqual(new[0]["kind"], "near_landmark")
        self.assertNotIn("visibility_method", new[0])
        self.assertEqual(data["semantic_observation_audit"]["approach_refinement"]["physical_added"], 1)
        refine_object_approaches(data, [f], Observer(f.xyz((25, 1)), False))
        self.assertEqual(obj["anchor"], "g00001")
        self.assertEqual([t["node"] for t in obj["targets"]], ["g00001", "g00000"])

    def test_inner_physical_landing_replaces_outer_route_anchor(self):
        data, f, obj = self.large_fixture()
        obj["anchor"] = obj["targets"][0]["node"] = "g00000"
        for _ in range(2):
            refine_object_approaches(data, [f], Observer(f.xyz((25, 1)), False))
            self.assertEqual(obj["anchor"], "g00001")
            self.assertEqual([t["node"] for t in obj["targets"] if t["approach_role"] == "primary"],
                             ["g00001"])

    def test_physical_primary_replaces_pending_role_and_revisit(self):
        data, f, obj = self.large_fixture()
        obj.update(targets=[], anchor=None)
        refine_object_approaches(data, [f], Observer(f.xyz((25, 1)), False))
        self.assertEqual(obj["approach_state"], "near")
        primary, = [t for t in obj["targets"] if t.get("approach_role") == "primary"]
        self.assertEqual(primary["node"], obj["anchor"])
        self.assertEqual(primary["status"], PHYSICAL_STATUS)
        self.assertFalse(data["approach_revisit_requests"])
        audit = data["semantic_observation_audit"]["approach_refinement"]
        self.assertEqual(audit["physical_new_primary"], 1)
        self.assertEqual(audit["trusted_verified_visibility"], 0)

    def test_small_object_can_use_nodes_on_opposite_sides(self):
        data, f, obj = self.large_fixture()
        obj.update(category="cup", position=[.3, .8, .15])
        points = [[x, .8, .15] for x in np.arange(.2, .41, .025)]
        obj["detections"][0]["values"] = {GRAPH_FIELD: encode_surface(points, GRAPH_VOXEL_M),
                                          "bounds_xyz": [[.2, .8, .15], [.4, .8, .15]]}
        refine_object_approaches(data, [f], Observer(f.xyz((25, 1)), False))
        self.assertEqual({t["node"] for t in obj["targets"]}, {"g00000", "g00001"})

    def test_extra_camera_station_cannot_bypass_a_wall(self):
        data, f, obj = self.large_fixture()
        obj["targets"].append(dict(obj["targets"][0], node="g00000", approach_role="alternative"))
        f.occupied[1, :] = True
        f.binding_walls[1, :] = True
        f.free[1, :] = False
        refine_object_approaches(data, [f], Observer(f.xyz((25, 1)), False))
        self.assertEqual([t["node"] for t in obj["targets"]], ["g00001"])

    def test_only_unambiguous_measured_parts_extend_owner_surface(self):
        def entity(name, z, height=.8):
            points = [[x, height, z] for x in np.arange(1., 2.51, .025)]
            return dict(category=name, status="confirmed", region="r", position=[1.75, height, z],
                        detections=[{"values": {GRAPH_FIELD: encode_surface(points, GRAPH_VOXEL_M)}}])

        bed = entity("bed", 1.5)
        board = entity("headboard", 1.35)
        entities = {"b": bed, "h": board}
        parts = matching_surface_parts(entities)
        self.assertEqual(set(parts["b"]), {"h"})
        for owner, part in (("cabinet", "drawer"), ("table", "tabletop")):
            pair = {"o": entity(owner, 1.5), "p": entity(part, 1.35)}
            self.assertEqual(set(matching_surface_parts(pair)["o"]), {"p"})
        self.assertFalse(matching_surface_parts(dict(entities, other=deepcopy(bed))))
        for invalid in (dict(board, region="other"), dict(board, status="uncertain"),
                        entity("footboard", .5), entity("headboard", 1.35, 2.),
                        entity("cabinet", 1.35)):
            self.assertFalse(matching_surface_parts({"b": bed, "h": invalid}))

        nav = np.ones((40, 40), bool)
        f = Floor(0, 0., .1, (0, 0), nav.copy(), ~nav, np.ones_like(nav, float), nav, links=set())
        nodes = {"top": dict(position=f.xyz((17, 8)), adjacent=["edge"], regions=["r"], floor=0)}
        f.occupied[:, 13:16] = True
        f.binding_walls[:, 13:16] = True
        args = (bed, nodes, f, "r", {(17, 8)})
        self.assertFalse(physical_landings(*args, near_m=1.1))
        target, = physical_landings(*args, near_m=1.1, parts=parts["b"])
        self.assertEqual(target["surface_component"], "h")
        self.assertEqual(target["node"], "top")
        f.occupied[:, 11] = True
        f.binding_walls[:, 11] = True
        self.assertFalse(physical_landings(*args, near_m=1.1, parts=parts["b"]))

    def test_rejects_walls_wrong_region_and_unreachable_node_but_not_furniture(self):
        data, f, obj = self.large_fixture()
        nodes = data["geometry"]["nodes"]
        reachable = {tuple(c) for c in np.argwhere(f.nav)}
        nodes["g00000"]["regions"] = ["other"]
        self.assertFalse(physical_landings(obj, nodes, f, "r", reachable, near_m=1.1))
        nodes["g00000"]["regions"] = ["r"]
        self.assertFalse(physical_landings(obj, nodes, f, "r", set(), near_m=1.1))
        f.occupied[1, :] = True
        f.free[1, :] = False
        self.assertTrue(physical_landings(obj, nodes, f, "r", reachable, near_m=1.1))
        f.binding_walls[1, :] = True
        self.assertFalse(physical_landings(obj, nodes, f, "r", reachable, near_m=1.1))

    def test_rejects_missing_surface_and_two_isolated_voxels(self):
        data, f, obj = self.large_fixture()
        nodes = data["geometry"]["nodes"]
        reachable = {tuple(c) for c in np.argwhere(f.nav)}
        values = obj["detections"][0]["values"]
        values.pop(GRAPH_FIELD)
        self.assertFalse(physical_landings(obj, nodes, f, "r", reachable, near_m=1.1))
        values[GRAPH_FIELD] = encode_surface([[.2, .8, .15], [.3, .8, .15]], GRAPH_VOXEL_M)
        self.assertFalse(physical_landings(obj, nodes, f, "r", reachable, near_m=1.1))


def test_export_checks_final_approach_membership_once(tmp_path):
    from unittest.mock import patch
    import pytest
    from cognitive_vln.io import read_json
    from cognitive_vln.semantic import evaluate
    from cognitive_vln.semantic.map_export import freeze_and_export
    from cognitive_vln.semantic.map_knowledge_state import MapKnowledgeState

    data, floor, obj = fixture()
    rooms = data["semantic"]["regions"]
    rooms["r"].update(category="bathroom", status="confirmed")
    before = deepcopy(rooms["r"])
    refine_object_approaches(data, [floor], Observer(floor.xyz((16, 1))))
    landing = obj["anchor"]
    assert rooms["r"] == {**before, "nodes": before["nodes"] + [landing]}
    # The final map uses the same physical partition regardless of station order.
    rooms["r"]["nodes"].reverse()
    data["semantic"].pop("region_groups")
    data["semantic"]["relations"] = {}
    data["source"].update(uses_reference_geometry=False,
        elevation_connector_protocol=evaluate.ELEVATION_CONNECTOR_PROTOCOL,
        task_mapping_protocol="task_integrated_semantic_then_global_v3",
        whole_map_review_mode="online_gpt_native_finalize",
        online_finalization={"protocol":"online_gpt_native_finalize_v1","repeated_final_gpt_review":False,
                             "pending_core_region_count":1},
        region_partition_protocol=evaluate.GLOBAL_REGION_PROTOCOL)
    data.update(schema_version=7, floor_maps=[floor.dictionary()],
        region_refinement={"protocol":evaluate.GLOBAL_REGION_PROTOCOL},
        settings={"geometry_mode":"sensor_connected"},
        exploration_audit={"ready":True, "reference_used":False,
                           "completion_claim":"task_integrated_then_global_sensor_evidence_only"},
        decision_graph={"nodes":["g00000"],"edges":{}})
    store = MapKnowledgeState(tmp_path / "agent", "scene", {}, "sensor")
    store.program_update(phase="freeze")
    with patch.object(evaluate, "audit_region_connectivity", wraps=evaluate.audit_region_connectivity) as audit:
        freeze_and_export(store, data, tmp_path)
    audit.assert_called_once()
    exported = read_json(tmp_path / "map.json")
    assert audit.call_args.args[0] == exported
    assert exported["source"]["online_finalization"]["pending_core_region_count"] == 0
    assert exported["source"]["freeze_status"] == "complete"
    assert read_json(tmp_path / "region_connectivity_audit.json")["connected"]
    assert landing in exported["semantic"]["regions"]["r"]["nodes"]
    bad = deepcopy(exported)
    bad["geometry"]["nodes"][landing]["cell"] = [30, 1]
    with pytest.raises(ValueError, match="outside assigned cells"):
        evaluate.validate_frozen_map(bad, "map_only")
    bad = deepcopy(exported)
    bad["semantic"]["regions"]["r"]["nodes"].append(landing)
    with pytest.raises(ValueError, match="overlapping region membership"):
        evaluate.validate_frozen_map(bad, "map_only")


class NearApproaches(unittest.TestCase):
    def test_observed_cell_generates_connected_node_and_reuses_it(self):
        data, f, obj = fixture()
        data["semantic"]["entities"]["b"] = deepcopy(obj)
        old = deepcopy(data["geometry"])
        pose = f.xyz((16, 1))
        refine_object_approaches(data, [f], Observer(pose))
        nodes, edges = data["geometry"]["nodes"], data["geometry"]["edges"]
        self.assertEqual(len(nodes), 3)
        self.assertEqual(obj["targets"][0]["approach_quality"], "near")
        self.assertEqual(obj["targets"][0]["visibility_method"], "registered_observation")
        ident = obj["anchor"]
        self.assertEqual(nodes[ident]["position"], pose)
        self.assertEqual(data["semantic"]["entities"]["b"]["anchor"], ident)
        self.assertIn(ident, data["semantic"]["regions"]["r"]["nodes"])
        self.assertIn(ident, data["semantic"]["region_groups"]["suite"]["nodes"])
        for e, r in old["edges"].items():
            self.assertEqual(edges[e], r)
        assert_connected_graph(nodes, edges)
        for e in set(edges)-old["edges"].keys():
            chain = [tuple(x) for x in edges[e]["cells"]]
            self.assertTrue(all(b in dict(f.neighbors(a)) for a, b in zip(chain, chain[1:])))
        self.assertEqual(data["semantic_observation_audit"]["approach_refinement"]["generated_nodes"], 1)
        # A new low-level small-object spur must not force a high-level node.
        for o in data["semantic"]["entities"].values():
            o["category"] = "cup"
        refresh_dimensions(nodes, edges, data["semantic"]["entities"])
        high = decision_graph(nodes, edges, data["semantic"]["entities"], core_landmarks=True,
                              region_anchors={"r": ["g00000"]})
        self.assertNotIn(ident, high["nodes"])
        assert_connected_graph(nodes, edges, high)

    def test_no_visibility_creates_pending_candidate_and_never_promotes(self):
        data, f, obj = fixture()
        refine_object_approaches(data, [f], Observer(f.xyz((6, 1))))
        self.assertEqual(len(data["geometry"]["nodes"]), 3)
        self.assertEqual(obj["targets"][0]["kind"], "candidate_landmark")
        self.assertEqual(obj["targets"][0]["approach_quality"], "candidate_near")
        self.assertEqual(obj["targets"][0]["visibility_method"], "unverified")
        self.assertEqual(data["approach_revisit_requests"][0]["node"],obj["anchor"])
        nodes, edges = data["geometry"]["nodes"], data["geometry"]["edges"]
        refresh_dimensions(nodes, edges, data["semantic"]["entities"])
        self.assertNotIn("semantic_goal", nodes[obj["anchor"]]["roles"])
        high = decision_graph(nodes, edges, data["semantic"]["entities"], core_landmarks=True,
                              region_anchors={"r": ["g00000"]})
        self.assertIsNone(obj["decision_anchor"])
        self.assertIsNotNone(obj["coarse_anchor"])

    def test_unverified_connectivity_never_creates_node(self):
        data, f, obj = fixture()
        f.links = {pair for pair in f.links if not (pair[0][0] == 10 and pair[1][0] == 11)}
        refine_object_approaches(data, [f], Observer(f.xyz((16, 1)), True))
        self.assertEqual(len(data["geometry"]["nodes"]), 3)
        self.assertEqual(obj["approach_state"], "fallback_visible")
        self.assertLess(data["geometry"]["nodes"][obj["anchor"]]["position"][0],1.1)
        self.assertGreater(obj["targets"][0]["approach_range_m"],1.1)
        assert_connected_graph(data["geometry"]["nodes"],data["geometry"]["edges"])

    def test_candidate_does_not_generate(self):
        data, f, obj = fixture()
        obj["status"] = "unconfirmed_detection"
        refine_object_approaches(data, [f], Observer(f.xyz((16, 1))))
        self.assertEqual(len(data["geometry"]["nodes"]), 2)
        self.assertEqual(obj["approach_refinement_reason"], "unconfirmed_entity_no_new_node")

    def test_large_object_near_footprint_without_center_distance(self):
        data, f, obj = fixture()
        obj["position"] = [2.45, .8, .15]
        obj["detections"] = [{"values": {"bounds_xyz": [[1., .4, .1], [3., 1., .2]]}}]
        refine_object_approaches(data, [f], Observer(f.xyz((5, 1))))
        self.assertEqual(len(data["geometry"]["nodes"]), 2)
        self.assertEqual(obj["approach_state"], "near")
        self.assertAlmostEqual(obj["targets"][0]["approach_range_m"], .45)

    def test_rgbd_supported_candidate(self):
        data, f, obj = fixture()
        # Actual view is outside near range; an available ray from a new
        # station into the detected surface is sufficient.
        refine_object_approaches(data, [f], Observer(f.xyz((11, 1)), True))
        self.assertEqual(obj["targets"][0]["visibility_method"], "rgbd_sightline")
        self.assertEqual(obj["approach_state"], "near")
        assert_connected_graph(data["geometry"]["nodes"], data["geometry"]["edges"])

    def test_raw_reference_without_previous_view_can_generate(self):
        data, f, obj = fixture()
        obj["targets"] = []
        obj["views"] = []
        obj["evidence_refs"] = ["f:front"]
        refine_object_approaches(data, [f], Observer(f.xyz((16, 1))))
        self.assertEqual(obj["approach_state"], "near")
        self.assertEqual(len(data["geometry"]["nodes"]), 3)

    def test_remote_view_not_stop_evidence(self):
        from types import SimpleNamespace
        from cognitive_vln.semantic.navigation import Planner
        data, f, obj = fixture()
        refine_object_approaches(data, [f], Observer(f.xyz((5, 1))))
        fake = SimpleNamespace(
            nodes=data["geometry"]["nodes"], edges=data["geometry"]["edges"],
            blocked=set(), cfg={"nearby_approach_m": 1.0}, policy="map_only",
            regions={"r": {"label": "bathroom"}}, entities={"a": obj},
            targets={"g00001": [("a", "observe_landmark")]}, possible_target_ids=set())
        facts = Planner.nearby_approaches(fake, f.xyz((5, 1)), "g00001")
        self.assertEqual(facts, [{"current_region": "r", "name": "bathroom"}])

    def test_far_observation_not_a_gate_for_existing_node(self):
        data, f, obj = fixture()
        obj["position"]=[1.45,.8,.15]
        # The valid station at x=.55 is 0.9m from the object but >0.95m
        # from the historical observer. A valid RGB-D ray is sufficient.
        obj["targets"]=[]
        refine_object_approaches(data,[f],Observer(f.xyz((26,1)),True))
        self.assertEqual(obj["anchor"],"g00001")
        self.assertEqual(obj["approach_state"],"near")
        self.assertGreater(obj["targets"][0]["observation_offset_m"],.95)
        self.assertEqual(len(data["geometry"]["nodes"]),2)

    def test_pending_candidate_never_stop_evidence(self):
        from types import SimpleNamespace
        from cognitive_vln.semantic.navigation import Planner
        data,f,obj=fixture()
        refine_object_approaches(data,[f],Observer(f.xyz((5,1))))
        n=obj["anchor"]
        fake=SimpleNamespace(nodes=data["geometry"]["nodes"],edges=data["geometry"]["edges"],
            blocked=set(),cfg={"nearby_approach_m":1.0},policy="map_only",
            regions={"r":{"label":"bathroom"}},entities={"a":obj},
            targets={n:[("a","candidate_landmark")]},possible_target_ids={"a"})
        self.assertEqual(Planner.nearby_approaches(fake,fake.nodes[n]["position"],n),
                         [{"current_region":"r","name":"bathroom"}])

    def test_missing_reference_still_gets_safe_same_room_candidate(self):
        data,f,obj=fixture()
        obj["region"]="r"
        obj["views"]=[]
        obj["targets"]=[]
        refine_object_approaches(data,[f],Observer(f.xyz((5,1))))
        self.assertEqual(obj["approach_state"],"candidate_near")
        self.assertEqual(data["semantic_observation_audit"]["approach_refinement"]["trusted_with_approach"],1)
        self.assertTrue(data["approach_revisit_requests"])

    def test_multiview_sightline_combines_measured_free_space(self):
        from cognitive_vln.semantic.map import Observations
        from unittest.mock import patch
        observer=Observations({"a": {"views": {"front": {}}}},None,{},[])
        points=np.zeros((4,3))
        with patch.object(observer,"_ray_samples",return_value=points), \
             patch.object(observer,"_visibility_views",return_value=["b:front"]), \
             patch.object(observer,"_depth_support",side_effect=[
                 (np.array([False,False,True,True]),True),
                 (np.array([True,True,False,False]),False)]):
            self.assertEqual(observer.multi_view_sightline("a:front",[0,0,0],[1,1,1]),
                             ["a:front","b:front"])
        with patch.object(observer,"_ray_samples",return_value=points), \
             patch.object(observer,"_depth_support",return_value=(np.ones(4,dtype=bool),False)):
            self.assertIsNone(observer.multi_view_sightline("a:front",[0,0,0],[1,1,1]))

    def test_real_depth_projection_across_two_cameras(self):
        from cognitive_vln.semantic.map import Observations
        def frame(z):
            c={"position":[0.,1.,z],"rotation_xyzw":[0.,0.,0.,1.],
               "fx":16.,"fy":16.,"cx":15.5,"cy":15.5,"width":32,"height":32}
            return {"pose":{"position":[0.,0.,z]},
                    "views":{"front":{"camera":c,"depth":"synthetic"}}}
        observer=Observations({"a":frame(0.),"b":frame(1.)},None,{},[])
        # Both cameras view the plane z=-2. Point z=+.5 is behind the
        # original camera but visible in the second camera.
        observer.depths={"a:front":np.full((32,32),2.),"b:front":np.full((32,32),3.)}
        point=[0.,0.,.5];surface=[0.,1.,-2.]
        self.assertFalse(observer.depth_visible_at("a:front",point,surface))
        self.assertEqual(observer.multi_view_sightline("a:front",point,surface),
                         ["a:front","b:front"])
        observer.depths["b:front"][:]=.2
        self.assertIsNone(observer.multi_view_sightline("a:front",point,surface))
        observer.depths["b:front"][:]=3.
        observer.depths["a:front"][:]=1.5
        self.assertIsNone(observer.multi_view_sightline("a:front",point,surface))
