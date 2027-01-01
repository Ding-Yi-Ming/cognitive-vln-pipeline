from types import SimpleNamespace

import json
import numpy as np
import pytest

from goal_route_tasks import segment_goals
from keypoint_paths import PointIndex
from prepare_goal_segments import cut_command, fgr_cuts, locate, select, shared_cuts

HEAD = "Walk to the table."
TAIL = "Turn left and enter the kitchen."
TEXT = HEAD + " " + TAIL


def test_original_words_align_across_both_sides_of_a_boundary():
    r = dict(instructions=[TEXT], chunk_view=[[[1, 2], [2, 3]]],
             new_instructions=repr([[HEAD[:-1].split(), TAIL[:-1].split()]]), path=list("abc"))
    assert [(i, h) for i, h, _ in fgr_cuts(TEXT, r)] == [(1, HEAD)]
    assert not list(fgr_cuts(TEXT, dict(r, instructions=["another", TEXT])))
    r["chunk_view"][0][1][0] = 1
    assert not list(fgr_cuts(TEXT, r))
    for invalid in ("Turn to your right.", "Walk straight ahead.", "Walk to the table and",
                    "There's a chair at the head of the table.", "Take a slight left."):
        assert cut_command(invalid + " " + TAIL, len(invalid)+1) is None


def test_two_clocks_unequal_paths_and_unheard_words():
    row = dict(instruction_id=3, scan="s", path=list("abc"), instruction=TEXT,
               timed_instruction=[dict(word=HEAD, end_time=2.), dict(word=TAIL, start_time=3.)])
    guide = dict(guide=3, scene="s", id="rxr/1", poses=[[0, 1], [1.1, 4], [4.1, 8]])
    following = dict(guide, listener=13, panos=list("adbc"),
                     poses=[[0, 1], [1.1, 2], [2.1, 4], [4.1, 8]])
    idx, text, proof = next(shared_cuts(row, guide, following))
    assert (idx, text, proof["listener_index"]) == (1, HEAD, 2)
    assert not list(shared_cuts(row, guide, dict(following, panos=list("adxc"))))
    with pytest.raises(ValueError):
        list(shared_cuts(row, guide, dict(following, id="rxr/2")))
    del row["timed_instruction"][1]["start_time"]
    assert not list(shared_cuts(row, guide, following))


def test_localization_stays_on_demonstrated_walk_and_checks_input_at_load(tmp_path):
    from collections import Counter
    graph = SimpleNamespace(xyz=[[i*2., 0, 0] for i in range(7)],
                            links={u: {v: SimpleNamespace(length=4.) for v in (u-2, u+2)
                                       if 0 <= v <= 6} for u in (0, 2, 4, 6)})
    xyz = np.array(graph.xyz)
    ref, route = xyz[[0, 2, 6]], [0, 2, 4, 6]
    assert locate(route, xyz, ref, 1)[0] == 1
    assert locate(route, xyz, ref + [0, 1, 0], 1) is None
    assert locate(route, xyz, ref[::-1], 1) is None
    demo = dict(route=route, source="r2r", trajectory="12", text=TEXT,
                rotation=[0, 0, 0, 1], stops=[6])
    rows = {"1": demo}
    tasks = {"1": (ref, [(1, HEAD, {"method": "fgr2r"})])}
    row, = select("s", graph, rows, tasks, Counter())
    uncertain = {"1": (ref, tasks["1"][1] + [(1, "Walk past the table.", {"method": "fgr2r"})])}
    assert not list(select("s", graph, rows, uncertain, Counter()))
    bank = {"s": SimpleNamespace(index=PointIndex(graph))}
    path = tmp_path / "queries"

    def get(**diff):
        path.write_text(json.dumps(dict(row, **diff)) + "\n")
        return segment_goals(path, bank, {"1": ("s", demo)})

    assert get()["s"]["1@1"]["stops"] == [2]
    for invalid in (dict(text=TEXT), dict(ref_id="heldout"), dict(stops=[2, 4]),
                    dict(stops=[6]), dict(scene="x"), dict(rotation=[1]), dict(start=6),
                    dict(text=HEAD.replace("table", "lamp"))):
        with pytest.raises(ValueError):
            get(**invalid)
