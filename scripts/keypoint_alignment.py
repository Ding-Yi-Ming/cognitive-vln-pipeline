"""Put matched instructions in the same map read, without repeating any demos."""

import math
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import accumulate, combinations, groupby, zip_longest
from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

if TYPE_CHECKING:
    from cognitive_vln.map_policy.dataset import Segment

ALIGN_WEIGHT = 0.15
FORK_WEIGHT = 0.25


@dataclass
class HistoryPair:
    original: int
    alternate: "Segment"
    after: int
    return_edges: int
    shared_edge: bool = False


def _shared_arrivals(items, pool, stops, index, budget):
    """Pair distinct views only after both commands actually reach the same pose."""
    for i, j in combinations(range(len(items)), 2):
        a, b = items[i], items[j]
        if (a.eid not in pool.raw_starts or b.eid not in pool.raw_starts
                or pool.raw_starts[a.eid] != pool.raw_starts[b.eid]):
            continue
        da, db = pool.demos[a.eid], pool.demos[b.eid]
        if (da.scene != db.scene or start_pose(da) == start_pose(db)
                or min(len(da.route), len(db.route)) < 3
                or da.route[:2] != db.route[:2]
                or tuple(da.samples[1]["rotation"]) != tuple(db.samples[1]["rotation"])):
            continue
        split = next((k for k, (u, v) in enumerate(zip(da.route, db.route)) if u != v), None)
        if (split is None or not set(da.route[split:]).isdisjoint(db.route[split:])
                or not stops[a.eid].isdisjoint(stops[b.eid])
                or not stops[a.eid].isdisjoint(db.route) or not stops[b.eid].isdisjoint(da.route)):
            continue
        # Each history is a counterexample for the other command. Reject
        # pairs where only one direction is physically recoverable.
        if all(math.isfinite(index.tree(u[-1])[0][index.column[v[-1]]])
               and len(u) - 1 + len(index.path(u[-1], v[-1])) <= budget
               for u, v in ((da.route, db.route), (db.route, da.route))):
            yield i, j


def history_pairs(items, different, pool, stops, index, budget):
    """Compare commands from identical starts or verified common arrivals.

    Limit each history and each command to one extra use per batch. The final
    location must be wrong for the alternate command, and an executable path
    back to its original destination must still fit the physical edge budget.
    """
    from cognitive_vln.map_policy.dataset import Segment

    pairs, histories, commands = [], set(), set()
    candidates = [(i, j, False) for i, j in different]
    candidates.extend((i, j, True) for i, j in _shared_arrivals(items, pool, stops, index, budget))
    for left, right, shared in candidates:
        for i, j in ((left, right), (right, left)):
            if i in histories or j in commands:
                continue
            a, b = items[i], items[j]
            if a.eid not in pool.raw_starts or b.eid not in pool.raw_starts:
                continue
            da, db = pool.demos[a.eid], pool.demos[b.eid]
            if ((not shared and start_pose(da) != start_pose(db))
                    or pool.raw_starts[a.eid] != pool.raw_starts[b.eid]
                    or not stops[a.eid].isdisjoint(stops[b.eid])
                    or not stops[b.eid].isdisjoint(da.route)
                    or torch.equal(a.words, b.words)):
                continue
            node, goal = da.route[-1], db.route[-1]
            if node not in stops[a.eid] or goal not in stops[b.eid]:
                raise ValueError("History pairing requires verified training destinations")
            if not math.isfinite(index.tree(node)[0][index.column[goal]]):
                continue
            edges = len(index.path(node, goal))
            if len(da.route) - 1 + edges > budget:
                continue
            split = next((k for k, (u, v) in enumerate(zip(da.route, db.route)) if u != v),
                         min(len(da.route), len(db.route)))
            # Preserve every intervening action for the recurrent state. Only
            # poses are borrowed, never GO labels or the original target.
            poses = [da.samples[r["t"]] for r in a.samples]
            after = next((k for k, r in enumerate(poses) if r["t"] >= split), len(poses)-1)
            if after < 1 or poses[-1]["node"] != node:
                raise ValueError("Invalid alternate history boundary")
            events = a.events
            if shared:
                # The initial view affects the first edge's egocentric motion.
                # From that arrival onward the full edge history is identical.
                initial = db.samples[0]["initial_rotation"]
                events = b.events[:2] + a.events[2:]
                poses = [db.samples[0]] + [dict(row, initial_rotation=initial) for row in poses[1:]]
            alt = Segment(a.scene, b.eid, b.words, events, poses)
            pairs.append(HistoryPair(i, alt, after, edges, shared))
            histories.add(i)
            commands.add(j)
    return pairs


def history_loss(original_stop, alternate, pairs, items, base, stops):
    """Learn which instruction is complete at the very same terminal pose."""
    from keypoint_supervision import destination_columns, destination_loss

    segments = [p.alternate for p in pairs]
    columns = destination_columns(segments, base, stops)
    src, dst, selected, owner, counts = [], [], [], [], []
    ends = list(accumulate(len(s.samples) for s in items))
    cursor = 0
    for k, p in enumerate(pairs):
        n = len(p.alternate.samples)
        src.append(ends[p.original] - 1)
        dst.append(cursor + n - 1)
        selected.extend(range(cursor + p.after, cursor + n))
        owner.extend([k] * (n - p.after))
        counts.append(n - p.after)
        cursor += n
    # Both arms carry a stop label at the same pose, with opposite outcomes.
    # No waypoint target is imputed for an off-route instruction.
    binary = 0.5 * (F.softplus(-original_stop[src].float()) + F.softplus(alternate.stop[dst].float()))
    group = torch.tensor(owner, device=columns.device)
    area = destination_loss(alternate.goal[selected], columns[group])
    return binary, area.new_zeros(len(pairs)).index_add(0, group, area) / area.new_tensor(counts)


TURN = re.compile(r"\b(?:turn|take|go|walk|head)(?: to)?(?: a| the| your)? (left|right|around)\b", re.I)


def align_events(row, graph, landmarks):
    """Find one chronological witness for the spoken turns and landmark mentions.

    Landmarks are pairs of text offsets and possible route positions. The earliest
    feasible match leaves the largest suffix for later events. A landmark can
    coincide with a turn, but two spoken turns consume different departures.
    """
    turns = {"left": [], "right": [], "around": []}
    prev = row["heading"]
    for t, (a, b) in enumerate(zip(row["nodes"], row["nodes"][1:])):
        dx, _, dz = graph.xyz[b] - graph.xyz[a]
        angle = math.degrees(math.atan2(dx, -dz))
        turn = (angle - prev + 180) % 360 - 180
        prev = angle
        if -160 <= turn <= -28:
            turns["left"].append(t)
        if 28 <= turn <= 160:
            turns["right"].append(t)
        if abs(turn) >= 125:
            turns["around"].append(t)
    events = [(m.start(), True, turns[m[1].lower()]) for m in TURN.finditer(row["text"])]
    events.extend((offset, False, choices) for offset, choices in landmarks)
    progress, last_turn = 0, -1
    matches = []
    for offset, steering, choices in sorted(events):
        earliest = max(progress, last_turn + 1) if steering else progress
        progress = min((j for j in choices if earliest <= j < len(row["nodes"])), default=None)
        if progress is None or not 0 <= offset < len(row["text"]):
            return None
        if steering:
            last_turn = progress
        else:
            matches.append([offset, progress])
    return matches


def select_anchor_routes(graph, regions, references, episodes):
    """Keep one consistent route for all descriptions of a training trajectory."""
    groups = defaultdict(list)
    for source, episode in episodes:
        i = episode["id"]
        if i in references and "nodes" in references[i]:
            groups[source, episode["trajectory"]].append(episode)

    def room_sequence(nodes):
        return [room for room, _ in groupby(regions[u] for u in nodes)]

    selected = {}
    for group in groups.values():
        records = [references[e["id"]] for e in group]
        first = records[0]["alternative"]
        if not first or any(r["alternative"] != first or r["nodes"] != records[0]["nodes"]
                            for r in records):
            continue
        before, after = records[0]["nodes"], first["nodes"]
        if room_sequence(before) != room_sequence(after):
            continue
        for e in group:
            q = e["rotation"]
            row = dict(nodes=after, text=e["text"], heading=math.degrees(-2 * math.atan2(q[1], q[3])))
            if align_events(row, graph, []) is None:
                break
        else:
            selected.update((e["id"], first) for e in group)
    return selected


def start_pose(demo):
    return demo.scene, demo.route[0], tuple(demo.samples[0]["initial_rotation"])


def match_batches(pool, batches, seed, *, source="r2r"):
    """Keep scene order, batch sizes and text groups. Mix goals at each start."""
    rng = random.Random(seed)
    poses = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for eid, d in pool.demos.items():
        key = start_pose(d)
        if source == "rxr":
            # Keep the original command and its rewrite in the same block,
            # but only human instructions can supply contrasting histories.
            original = eid.removeprefix("rewrite/")
            key = (pool.raw_starts[original], d.route[:2])
        poses[d.scene][key][d.route].append(eid)
    ordered = {}
    for scene, starts in sorted(poses.items()):
        blocks = list(starts.values())
        rng.shuffle(blocks)
        ordered[scene] = []
        for block in blocks:
            paths = list(block.values())
            rng.shuffle(paths)
            for path in paths:
                rng.shuffle(path)
                if source == "rxr":
                    path.sort(key=lambda i: i.startswith("rewrite/"))
            # Interleave different routes before their alternative instructions.
            for row in zip_longest(*paths):
                ordered[scene].extend(i for i in row if i is not None)
    plan = []
    for src, (ids, groups) in batches:
        scene = pool.demos[ids[0]].scene
        if src != source or any(pool.demos[i].scene != scene for i in ids):
            raise ValueError("Mixed split or scene in matched pass")
        plan.append((src, ([ordered[scene].pop() for _ in ids], groups)))
    if any(ordered.values()):
        raise ValueError("Missing matched instructions")
    return plan


def matches(demos, stops):
    """Separate only unambiguous goals. Never label a shared exit as a negative."""
    same, different = [], []
    for i, j in combinations(range(len(demos)), 2):
        a, b = demos[i], demos[j]
        if start_pose(a) != start_pose(b) or min(len(a.route), len(b.route)) < 2:
            continue
        if a.route == b.route:
            same.append((i, j))
        elif stops[a.eid].isdisjoint(stops[b.eid]):
            different.append((i, j))
    return same, different


def cross_heading_goals(demos, stops, raw_starts):
    """Only compare destination sets. Each human command keeps its own view."""
    pairs = []
    for i, j in combinations(range(len(demos)), 2):
        a, b = demos[i], demos[j]
        if (a.eid in raw_starts and b.eid in raw_starts
                and raw_starts[a.eid] == raw_starts[b.eid]
                and a.scene == b.scene and a.route[0] == b.route[0]
                and min(len(a.route), len(b.route)) > 1
                and start_pose(a) != start_pose(b)
                and stops[a.eid].isdisjoint(stops[b.eid])):
            pairs.append((i, j))
    return pairs


def shared_forks(demos, stops, *, raw_starts=None):
    """Find decisions at a shared arrival before two routes diverge.

    Initial headings need not match after actually traversing a common path.
    Keep the start comparison strict and query each fork with its own events.
    Deduplicate across paraphrases and minibatch boundaries.
    """
    groups = defaultdict(list)
    for d in demos.values():
        if len(d.route) > 2:
            groups[d.scene, d.route[0], d.route[1]].append(d)
    forks = defaultdict(set)
    for group in groups.values():
        for a, b in combinations(group, 2):
            separated = stops[a.eid].isdisjoint(stops[b.eid])
            if not separated and not (
                raw_starts and a.eid in raw_starts and b.eid in raw_starts
                and raw_starts[a.eid] == raw_starts[b.eid] and a.route[-1] == b.route[-1]
            ):
                continue
            split = next((k for k, (u, v) in enumerate(zip(a.route, b.route))
                          if u != v), None)
            if split is None:  # A strict prefix has no second outgoing action.
                continue
            t = split - 1
            if tuple(a.samples[t]["rotation"]) != tuple(b.samples[t]["rotation"]):
                continue
            if not separated:
                # Same endpoint: require two distinct interior steps per way
                # outside both stop sets. Ignore tiny detours/early rejoins.
                left, right = a.route[split:split+2], b.route[split:split+2]
                if (min(len(left), len(right)) < 2 or not set(left).isdisjoint(right)
                        or not stops[a.eid].union(stops[b.eid]).isdisjoint(
                            (a.route[t], *left, *right))):
                    continue
            elif start_pose(a) != start_pose(b):
                # With distinct starting views, only mine clear separations.
                # A detour that rejoins the other route is weak evidence.
                if (a.route[t] in stops[a.eid] or a.route[t] in stops[b.eid]
                        or not set(a.route[split:]).isdisjoint(b.route[split:])):
                    continue
            for d in (a, b):
                forks[d.eid].add(t)
    return {i: sorted(times) for i, times in forks.items()}


def fork_prefix(demo, t):
    """Run the causal planner up to a fork, including actual prior decisions."""
    from cognitive_vln.map_policy.dataset import Segment

    if not 0 < t < len(demo.route) - 1:
        raise ValueError("Expected an interior fork")
    positions = [0]
    while positions[-1] != t:
        end = min(t, demo.end[positions[-1]])
        if end <= positions[-1]:
            raise ValueError("Unexecutable shared prefix")
        positions.append(end)
    return Segment(demo.scene, demo.eid, demo.words, demo.events[:t + 1],
                   [demo.samples[k] for k in positions])


def fork_loss(y, x, items, base, demos, stops):
    """At a shared pose teach each instruction's own endpoint and outgoing edge.

    GO is conditional: do not impose a step size, a STOP label, or a waypoint
    on the main rollout. All other reachable exits compete in the denominator.
    """
    from keypoint_supervision import branch_loss, destination_columns, destination_loss

    last = torch.as_tensor(x["episode_sizes"], device=y.goal.device).cumsum(0) - 1
    columns = destination_columns(items, base, stops)
    goals = destination_loss(y.goal[last], columns)
    next_nodes = [demos[s.eid].route[s.samples[-1]["t"] + 1] for s in items]
    departure = torch.tensor([base.index.column[u] for u in next_nodes],
                             device=y.goal.device)[:, None]
    branches = branch_loss(y.points[last].float().log_softmax(1),
                           x["departure"][last], departure)
    return goals, branches


def divergence(p, q):
    """Jensen-Shannon divergence, also defined on unreachable points."""
    m = ((p + q) * .5).clamp_min(1.e-30).log()
    return .5 * sum((x * (x.clamp_min(1.e-30).log() - m)).sum(1) for x in (p, q))


def decision_alignment(y, x, base, segments, pool, stops, *, goal_only=()):
    """At the shared start, compare the actual goal and outgoing edge distributions."""
    demos = [pool.demos[s.eid] for s in segments]
    same, different = matches(demos, stops)
    if any(s.samples[0]["t"] != 0 for s in segments):
        raise ValueError("Only comparison at the demonstrated start is valid")
    if not same and not different and not goal_only:
        return y.stop.new_zeros(()), same, different
    starts = torch.tensor([len(s.samples) for s in segments], device=y.goal.device)
    starts = starts.cumsum(0) - starts
    goal = y.goal[starts].float().softmax(1)
    move = y.points[starts].float()
    move = move.masked_fill(~move.isfinite().any(1, keepdim=True), 0).softmax(1)
    branches = torch.zeros_like(move).scatter_add(1, x["departure"][starts], move)
    cost = goal.new_zeros(())
    if same:
        i, j = torch.tensor(same, device=goal.device).T
        cost = .5 * (divergence(goal[i], goal[j]) + divergence(branches[i], branches[j])).mean()
    if different or goal_only:
        # Compare both instructions against both destinations, including all
        # interchangeable stopping points. No penalty for choosing another
        # legal waypoint along the same exit.
        rows = [(k, base.index.column[u]) for k, d in enumerate(demos) for u in stops[d.eid]]
        mask = torch.zeros_like(goal, dtype=torch.bool)
        row, col = torch.tensor(rows, device=goal.device).T
        mask[row, col] = True
        i, j = torch.tensor([*different, *goal_only], device=goal.device).T
        left, right = torch.cat((i, j)), torch.cat((j, i))
        logits = y.goal[starts[left]].float()

        def mass(indices):
            return logits.masked_fill(~mask[indices], -torch.inf).logsumexp(1)

        cost = cost + F.softplus(mass(right) - mass(left)).mean()
    if different:
        # Only identical poses can also supply a negative outgoing edge.
        i, j = torch.tensor(different, device=goal.device).T
        left, right = torch.cat((i, j)), torch.cat((j, i))
        first = torch.tensor([base.index.column[d.route[1]] if len(d.route) > 1 else 0
                              for d in demos], device=goal.device)
        correct, other = first[left], first[right]
        # Ranking two exits via their probability masses is invariant to the
        # distribution over distances beyond either exit.
        edges = branches.clamp_min(1.e-30).log()
        edge_rank = F.softplus(edges[left, other] - edges[left, correct])
        cost = cost + edge_rank.masked_fill(correct == other, 0).mean()
    return cost, same, different
