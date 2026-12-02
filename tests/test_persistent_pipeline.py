from math import dist
from pathlib import Path

import numpy as np
import pytest

from cognitive_vln.habitat import heading_vector
from cognitive_vln.io import file_digest
from cognitive_vln.pipeline.navigation import Task, run_navigation
from cognitive_vln.pipeline.planning import Planner
from cognitive_vln.pipeline.scoring import LocalQwen
from cognitive_vln.pipeline.state import TaskState
from cognitive_vln.pipeline.teacher import Reply, Teacher, TeacherError, update_semantics
from cognitive_vln.pipeline.world import Grid, World, validate


def quaternion(yaw):
    angle = np.radians(yaw) / 2
    return [0., float(np.sin(angle)), 0., float(np.cos(angle))]


def setup_world():
    world = World("toy", {"cell_m": .2, "floor_bin_m": .7}, {"radius_m": .1})
    for name, p in {
        "a": [0., 0., 1.], "b": [0., 0., -2.], "c": [-1.5, 0., -2.], "d": [2., 0., -2.]
    }.items():
        world.observe(name, {"position": p, "rotation_xyzw": [0., 0., 0., 1.]}, {}, None, None)
        world.grid.traverse(p, p)
    return world


def test_frozen_map_direction_order_and_evidence(tmp_path):
    world = setup_world()
    a, b, c, d = (world.node(world.observations[r]["position"], r) for r in "abcd")
    p, q = (world.nodes[id]["position"] for id in (a, b))
    world.grid.traverse(p, q)
    world.connect(a, b, [p, q], ["a", "b"])
    couch = world.entity("couch", "landmark", "a", [-.8, .5, .2], "yoloe_rgbd", .8, anchor=a)
    desk = world.entity("desk", "landmark", "b", [.8, .5, -1.2], "yoloe_rgbd", .9, anchor=b)
    edges = world.edges
    events = world.edge_events(edges[f"{a}>{b}"])
    assert [(e["entity_id"], e["side"]) for e in events if e["type"] == "pass_landmark"] == [
        (couch, "left"), (desk, "right")]
    assert f"{b}>{a}" not in edges
    world.connect(b, a, [q, p], ["b", "a"])
    events = world.edge_events(edges[f"{b}>{a}"])
    assert [(e["entity_id"], e["side"]) for e in events if e["type"] == "pass_landmark"] == [
        (desk, "left"), (couch, "right")]
    world.save(tmp_path, 1, {"teacher_mode": "toy"})
    old_hash = file_digest(tmp_path / "map.json")
    frozen = World.load(tmp_path / "map.json")
    assert len(frozen.edges) == 2 and frozen.nearest(q) == b
    assert all(e["evidence_refs"] for e in frozen.edges[f"{a}>{b}"]["events"])
    assert file_digest(tmp_path / "map.json") == old_hash
    (tmp_path / "occupancy.json").write_text("{}")
    with pytest.raises(ValueError, match="fingerprint"):
        World.load(tmp_path / "map.json")


def test_lookahead_masks_closed_or_dynamically_blocked_branches():
    world = setup_world()
    a, b, c, d = (world.node(world.observations[r]["position"], r) for r in "abcd")
    for incoming, outgoing in [(a, b), (b, c), (b, d)]:
        p, q = (world.nodes[n]["position"] for n in (incoming, outgoing))
        world.grid.traverse(p, q)
        world.connect(incoming, outgoing, [p, q], ["a", "b"])
    world.edges[f"{b}>{d}"]["status"] = "blocked"
    cfg = {"candidates": 10, "lookahead": 3, "beam_width": 20, "max_candidate_m": 6., "local_step_m": .75}
    planner = Planner(world, "E", cfg)
    local = Grid()
    p = world.nodes[a]["position"]
    cases = planner.candidates(p, heading_vector(0), local)
    assert any(len(r["edges"]) == 2 for r in cases)
    assert not any(f"{b}>{d}" in r["edges"] for r in cases)
    assert all(len(config["id"]) == 1 for config in cases)
    assert len(set(c["id"] for c in cases)) == len(cases)
    planner.seen(set(), {world.grid.key([-.6, 0, -2.])})
    cases = planner.candidates(p, heading_vector(0), local)
    assert not any(len(r["edges"]) == 2 for r in cases)
    unknown = Grid()
    assert not Planner(world, "A", cfg).allowed([p, [0, 0, .5]], unknown)


def test_first_left_room_with_distinct_directional_portals():
    state = TaskState("Go out of the room and take a left. Go into the first room on your left.", heading_vector(0), True)
    assert [p.kind for p in state.phases] == ["exit_region", "turn", "ordinal_entry"]
    assert not state.stop_allowed()

    def event(kind, entity, side=None, status="observed"):
        return {"type": kind, "side": side, "entity_id": entity, "confidence": .9, "status": status,
                "labels": ["door"], "reference_tangent_xyz": heading_vector(90).tolist(),
                "entity_kind": "portal"}

    state.observe(.8, heading_vector(0), [event("exit_region", "start")], True)
    state.observe(0, heading_vector(90), [], False)
    assert state.active.kind == "ordinal_entry"
    state.observe(.25, heading_vector(90), [event("pass_landmark", "right", "right")], True)
    state.observe(.25, heading_vector(90), [event("pass_landmark", "first", "left")] * 2, True)
    assert state.portals == {"first": 1}
    state.observe(.25, heading_vector(90), [event("cross_portal", "excluded", "left", "inferred")], True)
    assert state.portals == {"first": 1}
    state.observe(.25, heading_vector(90), [event("cross_portal", "first", "left")], True)
    assert state.active is None and state.stop_allowed()


def test_invalid_teacher_candidate_and_claims_do_not_change_geometry(tmp_path):
    world = setup_world()
    node = world.node(world.observations["a"]["position"], "a")
    case = {"choices": [{"id": "A"}]}
    reply = {"selected_candidate_id": "Z", "candidate_scores": {},
             "instruction_stage": "", "semantic_observations": [], "proposed_relations": [],
             "proposed_events": [], "decision_evidence": "", "uncertainty": []}
    with pytest.raises(TeacherError, match="illegal candidate"):
        Teacher.validate(reply, case)
    reply["selected_candidate_id"] = "A"
    reply["semantic_observations"] = [
        {"kind": "room", "category": "bedroom", "observation_ref": "a", "confidence": .8},
        {"kind": "landmark", "category": "hallucinated", "observation_ref": "fake", "confidence": 1.}
    ]
    reply["proposed_relations"] = [{"type": "connects", "entities": [node, "invented"],
                                    "observation_refs": ["a"], "confidence": 1.}]
    rejected = update_semantics(world, Reply.model_validate(reply), "a", node, .6)
    assert len(rejected) == 2 and not world.edges and not world.relations
    room = next(iter(world.entities.values()))
    assert room["position"] is None and room["status"] == "inferred"
    world.save(tmp_path, 1, {"teacher_mode": "toy"})


class OpenRoom:
    def reset(self, pos, rot):
        self.pos, self.yaw = np.array(pos, dtype=float), 0.
        self.steps = [self.pose()]
        return self.observe()

    def pose(self):
        return {"position": self.pos.tolist(), "rotation_xyzw": quaternion(self.yaw)}

    def forward(self):
        return heading_vector(self.yaw)

    def camera(self):
        return {"position": (self.pos + np.array([0, 1.25, 0])).tolist(), "rotation_xyzw": quaternion(self.yaw),
                "fx": 32., "fy": 32., "cx": 31.5, "cy": 31.5}

    def observe(self):
        return {"rgb": np.full((64, 64, 3), 128, dtype=np.uint8),
                "depth": np.full((64, 64), 6, dtype=np.float32)}

    def step(self, action):
        if action == "move_forward":
            self.pos += .25 * self.forward()
        else:
            self.yaw += 15. if action == "turn_left" else -15.
        self.steps.append(dict(self.pose(), collided=False, action=action))
        return self.observe()

    def path(self, *_args):
        raise AssertionError("policy must not ask for ground-truth pathfinding")


def test_deterministic_controller_bypasses_model_for_exact_instructions():
    from cognitive_vln.io import read_json
    cfg = read_json(Path(__file__).resolve().parents[1] / "configs/persistent-pipeline.json")
    world = setup_world()
    task = Task([0., 0., 0.], quaternion(0), "Walk straight ahead about 2 meters. Turn left 90 degrees, "
                                              "walk about 1 meter in that direction and stop.")

    class ForbiddenWorker:
        def call(self, _):
            raise AssertionError("exact motion should bypass Qwen")

    before = set(world.grid.traversed)
    run = run_navigation(OpenRoom(), task, world, cfg, "F", worker=ForbiddenWorker())
    assert run["terminal"] == "stop"
    assert len(run["completed_stages"]) == 3
    assert dist(run["steps"][-1]["position"], [-1., 0., -2.]) < .25
    assert run["llm"]["calls"] == 0 and run["llm"]["bypasses"] > 0
    assert set(world.grid.traversed) == before
    assert not world.edges


def test_replay_uses_cached_response_without_a_cloud_call(tmp_path):
    from cognitive_vln.io import digest, write_json
    cfg = {"model": "fixture-model", "max_output_tokens": 64, "retries": 1}
    cache = tmp_path / "replay"
    cache.mkdir()
    context = {"instruction": "Walk ahead.", "choices": [{"id": "A"}]}
    key = digest({"protocol": 1, "settings": ["fixture-model", 64], "context": context, "image_sha256": "jpg"})
    payload = {"selected_candidate_id": "A", "candidate_scores": {"A": .7}, "instruction_stage": "none",
               "semantic_observations": [], "proposed_relations": [], "proposed_events": [],
               "decision_evidence": "clear", "uncertainty": []}
    write_json(cache / f"{key}.json", payload)
    teacher = Teacher("replay", cfg, tmp_path, cache)
    row = {"id": "A", "kind": "scan", "repeat": 0}
    state = TaskState(context["instruction"], heading_vector(0), True)
    chosen, reply, trace = teacher.choose(context, b"", "jpg", [row], state, heading_vector(0))
    assert chosen == "A" and reply.model_dump() == payload
    assert trace["teacher"] == "replay"
    assert teacher.stats()["gpt_calls"] == 0 and teacher.stats()["cache_hits"] == 1
    chosen, reply, trace = teacher.choose(context, b"", "missing", [row], state, heading_vector(0))
    assert chosen == "A" and reply is None
    assert trace["teacher"] == "rules_fallback" and trace["errors"] == ["replay cache miss"]


def test_mapping_split_is_disjoint_and_policy_rows_have_no_reference():
    from cognitive_vln.io import read_json
    from cognitive_vln.pipeline.cli import select
    cfg = read_json(Path(__file__).resolve().parents[1] / "configs/persistent-pipeline.json")
    if not Path(cfg["annotation"]).is_file():
        pytest.skip("optional official data not installed")
    split = select(cfg)
    mapping = {row["trajectory_id"] for row in split["mapping"]}
    evaluation = {row["trajectory_id"] for row in split["evaluation"]}
    assert len(mapping) == 10 and len(evaluation) == 4 and mapping.isdisjoint(evaluation)
    assert all(set(row) == {"id", "trajectory_id", "start", "rotation", "instruction"}
               for row in split["mapping"] + split["evaluation"])


def test_qwen_protocol_contains_fixed_ids_and_structured_evidence_only():
    cfg = {"max_event_evidence": 3}
    planner = Planner(setup_world(), "F", cfg)

    class Worker:
        def call(self, request):
            assert request["ids"] == ["A", "B"]
            assert "['A', 'B']" not in request["prompt"]
            assert '"kind":"frontier"' in request["prompt"]
            assert '"position"' not in request["prompt"]
            assert "max_tokens" not in request
            return {"scores": {"A": -1., "Z": 0.}, "input_tokens": 30, "output_tokens": 0,
                    "seconds": .05, "peak_gpu_mib": 1., "peak_rss_mib": 1.}

    ranker = LocalQwen(Worker(), planner, {"bypass_exact_motion": True, "qwen_weight": .8, "logit_clip": 2.})
    forward = heading_vector(0)
    state = TaskState("Find the desk.", forward, True)
    task_rows = [
        planner.describe("a", "frontier", [[0, 0, 0], [0, 0, -1]], [], [], [], [], forward),
        planner.describe("b", "frontier", [[0, 0, 0], [-1, 0, 0]], [], [], [], ["desk"], forward),
    ]
    for ident, row in zip("AB", task_rows):
        row["id"] = ident
    with pytest.raises(ValueError, match="outside"):
        ranker.score(state.instruction, state, task_rows, forward)


def test_invalid_depth_remains_unknown():
    grid = Grid()
    camera = OpenRoom()
    camera.reset([0, 0, 0], quaternion(0))
    free, hit = grid.observe(np.zeros((64, 64), dtype=np.float32), camera.camera(), [0, 0, 0], 5.)
    assert not free and not hit
    assert grid.state([0., 0., -1.]) == "unknown"
