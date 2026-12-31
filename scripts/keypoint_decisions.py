"""Train on real, fixed-prefix choices. No reference is passed to the sampler."""

from collections import Counter
from dataclasses import asdict, dataclass, replace
import math
import random

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

import keypoint_grpo as pg


# Retain all supervised batches and all generated plans. Limit only extra branches.
BRANCHES = 4
CONTINUATIONS = 2
FORKS = 4
INTERVAL = 3
DAGGER_WEIGHT = .2
GRPO_WEIGHT = .1
PEER_WEIGHT = .1
HARD_WEIGHT = .5


@dataclass(frozen=True)
class Objectives:
    dagger: bool = False
    grpo: bool = False
    hard_pairs: bool = False
    critic_only: bool = False
    compare_stop: bool = False
    peer: bool = False
    selected_only: bool = False
    choice_only: bool = False
    arrivals: bool = False
    paired: bool = False

    def verify(self, counts):
        """Check what was actually trained rather than just reporting flags."""
        if self.paired:
            from keypoint_paired import verify
            verify(counts)
            return
        if (bool(counts["dagger"]) != self.dagger
                or bool(counts["hard_pairs"]) != self.hard_pairs
                or bool(counts["forks"]) != self.grpo
                or (not self.grpo and counts["gradient_batches"])
                or (not self.dagger and counts["fallback"])
                or counts["continuations"] != counts["alternatives"]*CONTINUATIONS
                or counts["informative"] != (counts["stop_promoted"] + counts["stop_discouraged"]
                                              + counts["moves_only_informative"])
                or (self.compare_stop and (not self.grpo or self.dagger or self.critic_only
                                           or counts["stop_checked"] != counts["forks"]))
                or (not self.compare_stop and counts["stop_checked"])
                or self.choice_only != bool(counts["choice_mixed"])
                or self.selected_only != bool(counts["screened"])
                or (self.selected_only and (counts["failed_routes"] != counts["selected_wrong"]
                    or counts["screened"] != counts["protected"] + counts["failed_routes"]
                    + counts["without_demo"]))
                or self.arrivals != bool(counts["arrival_seen"])
                or (self.arrivals and (not self.dagger or not counts["dagger"]
                    or counts["arrival_seen"] != counts["arrival_skipped"] + counts["dagger"]
                    or counts["dagger"] != counts["arrival_fix"] + counts["arrival_protect"]
                    or counts["arrival_passed"] > counts["dagger"]))
                or self.peer != bool(counts["peer_used"])
                or counts["peer_misses"] != counts["peer_no_donor"] + counts["peer_with_donor"]
                or counts["peer_with_donor"] != (counts["peer_skipped"] + counts["peer_used"]
                                                 + counts["peer_masked"])
                or counts["all_failed"] != counts["fallback"] + counts["skipped"] + counts["stop_only_win"]):
            raise ValueError("Decision updates disagreed with the selected objectives")


SUPERVISED = Objectives()
OBJECTIVES = {
    "joint": Objectives(dagger=True, grpo=True, hard_pairs=True),
    "dagger": Objectives(dagger=True),
    "grpo": Objectives(grpo=True),
    "grpo-stop": Objectives(grpo=True, compare_stop=True),
    "grpo-peer": Objectives(grpo=True, peer=True),
    "critic": Objectives(hard_pairs=True, critic_only=True),
    "critic-choice": Objectives(critic_only=True, choice_only=True),
    "dagger-selected": Objectives(dagger=True, selected_only=True),
    "dagger-arrival": Objectives(dagger=True, arrivals=True),
    "grpo-paired": Objectives(dagger=True, grpo=True, paired=True),
}


@dataclass(frozen=True)
class Decision:
    owner: int
    prefix: tuple  # real committed graph nodes, excluding the starting point
    at: int
    spent: int  # physical edges
    split: int  # physical position, possibly strictly inside the next leg
    targets: tuple = ()
    stop: bool = False
    recovery: bool = False

    @property
    def trusted(self):
        return self.stop or bool(self.targets)


def shared_end(a, b):
    """Index of last common physical observation, including the origin."""
    if a[0] != b[0]:
        raise ValueError("Different initial states")
    return next((i-1 for i, (u, v) in enumerate(zip(a, b)) if u != v), min(len(a), len(b))-1)


def boundaries(index, plan):
    """Map a physical divergence back to the choice that dispatched that leg."""
    if not plan.complete:
        raise ValueError("Unexecuted route")
    ends = [0]
    for point in plan.points:
        start = ends[-1]
        path = index.path(plan.route[start], point)
        ends.append(start + len(path))
        if tuple(path) != plan.route[start+1:ends[-1]+1]:
            raise ValueError("Prefix disagrees with the directed executor")
    if ends[-1] != len(plan.route)-1:
        raise ValueError("Unexplained motion")
    return ends


def safe_actions(index, path, left):
    """All different next points whose actual execution preserves the suffix."""
    if len(path)-1 > left or len(path) != len(set(path)):
        return set()
    choices = set()
    for j, node in enumerate(path[1:], 1):
        if tuple(index.path(path[0], node)) != path[1:j+1]:
            # A shortest-path tree cannot re-enter this exact prefix later.
            break
        choices.add(node)
    return choices


def corrections(index, owner, bad, good, demo, stops, budget):
    """Correct a bad route once, then teach recovery at the first real wrong arrival.

    A demonstrated suffix or a successful sampled continuation is evidence.
    An endpoint label alone cannot tell us which route a human intended.
    """
    path = bad.route
    if path[-1] in stops:
        raise ValueError("Never correct a successful alternative")
    if demo and (demo[0] != path[0] or demo[-1] not in stops):
        raise ValueError("Unverified reference")
    ends = boundaries(index, bad)
    # A harmless early detour that rejoins the same demonstration should not
    # be blamed for a later mistake. Only accept a unique, forward rejoin.
    ref = tuple(demo)
    offset = 0
    split = shared_end(path, ref) if ref else 0
    if ref and len(set(ref)) == len(ref):
        last = {u: j for j, u in enumerate(ref)}
        for i in ends[1:]:
            j = last.get(path[i], -1)
            if i > split and j >= split + offset:
                offset = j - i
                split = i + shared_end(path[i:], ref[j:])
    # A correct STOP site on the final approach takes precedence over
    # prescribing further motion. Do not stop on an arbitrary early crossing.
    if ref:
        terminal = next((i for i in reversed(range(split+1)) if path[i] in stops), None)
        if terminal is not None and all(u in stops for u in path[terminal:split+1]):
            split = terminal
    elif good:
        split = max(shared_end(path, q.route) for q in good)
    else:
        # Unlabelled movement is not an expert. A visited positive STOP is.
        split = next((i for i, u in enumerate(path) if u in stops), 0)
    k = max(i for i, end in enumerate(ends) if end <= split)
    start = ends[k]
    at = path[start]
    prefix = bad.points[:k]
    actions = set()
    if ref and start+offset >= 0 and at == ref[start+offset]:
        actions |= safe_actions(index, ref[start+offset:], budget-start)
    elif path[split] in stops:
        actions |= safe_actions(index, path[start:split+1], budget-start)
    for q in good:
        # A successful continuation guarantees that the action is admissible
        # only if it shares the exact physical history and local pose.
        if q.route[:start+1] == path[:start+1]:
            actions |= safe_actions(index, q.route[start:], budget-start)
    primary = Decision(owner, prefix, at, start, split,
                       () if at in stops else tuple(sorted(actions)), at in stops)
    result = [primary]
    if k == len(bad.points):
        return result
    # The preceding waypoint may have been far before the physical fork.
    # Only now is there another opportunity to intervene.
    arrival = ends[k+1]
    here = path[arrival]
    back = set()
    if here not in stops and ref and split+offset < len(ref):
        suffix = ref[split+offset:]
        if here in suffix and suffix.count(here) == 1:
            target = suffix[suffix.index(here):]
        elif (here != suffix[0] and math.isfinite(index.tree(here)[0][index.column[suffix[0]]])):
            # Check the reverse direction independently. Never assume an
            # undirected graph or a direct shortcut to the final object.
            target = (here, *index.path(here, suffix[0]), *suffix[1:])
        else:
            target = ()
        if target and target[-1] in stops:
            back = safe_actions(index, target, budget-arrival)
    if back or here in stops:
        result.append(Decision(owner, bad.points[:k+1], here, arrival, split,
                               tuple(sorted(back)), here in stops, True))
    return result


def narrow_expert(found, bad, good, anchors):
    """Retain executable dispatches to verified keypoints, never every crossed node."""
    out = []
    for t in found:
        if t.stop:
            out.append(t)
            continue
        allowed = set(anchors)
        history = bad.route[:t.spent+1]
        for success in good:
            if success.route[:t.spent+1] == history:
                allowed.update(success.points)
        allowed.difference_update(history)
        targets = tuple(u for u in t.targets if u in allowed)
        # If this very dispatch has a verified continuation, the blame
        # cannot be localized to it. Do not train against it or repeat it.
        if targets and (len(t.prefix) == len(bad.points) or bad.points[len(t.prefix)] not in t.targets):
            out.append(replace(t, targets=targets))
    return out


@dataclass(frozen=True)
class PeerFork:
    decision: Decision
    rejected: int | None  # None means the failed greedy plan stopped here.
    donors: tuple  # (instruction row, proposal slot), for audit only


def peer_forks(index, batch, groups, budget, stats):
    """A successful wording can supply a counterexample for a five-way miss.

    Spans were built on the same source, scene, human trajectory, pose, goal
    and anchors. Different phrasings can still have different keypoints.
    Locate the latest physical fork, then return to the student's dispatch
    point. Never copy a donor's prefix, language, length or policy gradient.
    """
    if batch.labels is None or len(groups) != len(batch.starts):
        raise ValueError("Peer comparison requires a matched demonstration batch")
    forks = []
    for span in batch.spans:
        stops = set(batch.rows[span[0]]["stops"])
        first = batch.starts[span[0]]
        good = []
        for i in span:
            s, row = batch.starts[i], batch.rows[i]
            if (s.eid != row["eid"] or s.node != first.node or tuple(s.rotation) != tuple(first.rotation)
                    or set(row["stops"]) != stops or row["route"][0] != s.node or row["route"][-1] not in stops
                    or any(not p.complete or p.route[0] != s.node or len(p.route)-1 > budget for p in groups[i])):
                raise ValueError("Invalid peer start, success set or route")
            good.extend((i, j, q) for j, q in enumerate(groups[i]) if q.route[-1] in stops)
        covered = {i for i, _, _ in good}
        stats.update(peer_seen=len(span), peer_misses=len(span)-len(covered))
        for i in span:
            if i in covered:
                continue
            if not good:
                stats["peer_no_donor"] += 1
                continue
            stats["peer_with_donor"] += 1
            bad, demo = groups[i][0], batch.rows[i]["route"]
            split = max(shared_end(bad.route, q.route) for _, _, q in good)
            ends = boundaries(index, bad)
            k = max(j for j, edge in enumerate(ends) if edge <= split)
            spent = ends[k]
            at = bad.route[spent]
            rejected = bad.points[k] if k < len(bad.points) else None
            # Do not penalize an action that still follows the demonstration
            # through this fork, or a forced STOP with no remaining budget.
            if spent >= budget or (rejected is not None and shared_end(bad.route, demo) > split):
                stats["peer_skipped"] += 1
                continue
            donors, targets = [], set()
            for row, slot, q in good:
                if shared_end(bad.route, q.route) != split:
                    continue
                # A dispatch may have been in the middle of a donor's leg.
                # Recheck the exact suffix under the directed executor.
                if len(q.route) > spent+1:
                    if at in stops or len(set(q.route[spent:])) != len(q.route)-spent:
                        continue
                    to = next(x for x in boundaries(index, q) if x > spent)
                    dest = q.route[to]
                    if dest == rejected or tuple(index.path(at, dest)) != q.route[spent+1:to+1]:
                        continue
                    targets.add(dest)
                donors.append((row, slot))
            if not donors:
                stats["peer_skipped"] += 1
                continue
            decision = Decision(i, bad.points[:k], at, spent, split, tuple(sorted(targets)), at in stops)
            forks.append(PeerFork(decision, rejected, tuple(donors)))
    return forks


def ordered_objects(route, observations):
    # An inversion needs two distinct observations. Ties do not establish order.
    first = {}
    for i, u in enumerate(route):
        for obj in observations[u][0]:
            first.setdefault(obj, i)
    return first


def pair_tags(positive, negative, stops, observations):
    """Observable indicators of ambiguity, without claiming referent labels."""
    split = shared_end(positive, negative)
    tags = []
    if any(u in stops for u in negative[:-1]):
        tags.append("missed_stop")
    if split+1 < min(len(positive), len(negative)):
        if split:
            tags.append("late_fork")
        objects, _, (x, z) = observations[positive[split]]
        ax, az = observations[positive[split+1]][2]
        bx, bz = observations[negative[split+1]][2]
        a, b = (ax-x, az-z), (bx-x, bz-z)
        norm = math.hypot(*a)*math.hypot(*b)
        if objects and norm > 1.e-8 and sum(u*v for u, v in zip(a, b)) < .9999*norm:
            tags.append("landmark_turn")
    a, b = ordered_objects(positive, observations), ordered_objects(negative, observations)
    common = a.keys() & b.keys()
    if any(a[u] < a[v] and b[u] > b[v] for u in common for v in common):
        tags.append("landmark_order")
    (left, x, _), (right, y, _) = (observations[p[-1]] for p in (positive, negative))
    if left and right and left[0] != right[0] and x & y:
        tags.append("within_room")
    return tags


def observations_for(state):
    m = state.map_memory
    # Keep only the label-free neighbourhood IDs on CPU. Both maps have
    # their own topology. No learned feature survives an optimizer step.
    index = state.index
    if not hasattr(index, "_decision_objects"):
        ids = index._route_observations[1].tolist()
        rooms = m.members[m.rows].bool().tolist()
        xy = m.xyz[m.rows][:, (0, 2)].float().tolist()
        index._decision_objects = {
            int(node): (tuple(v for v in objs if v >= 0), {j for j, bit in enumerate(mask) if bit}, loc)
            for node, objs, mask, loc in zip(index.rows, ids, rooms, xy, strict=True)}
    return index._decision_objects


def hard_pairs(groups, accepted, observations, stats, audit, likelihood):
    """Only real proposals. Count every physical route once for pair training."""
    rows, examples = [], []
    for i, (group, stops) in enumerate(zip(groups, accepted, strict=True)):
        unique = {}
        for j, proposal in enumerate(group):
            if proposal.complete:
                unique.setdefault(proposal.route, j)
        right = [j for route, j in unique.items() if route[-1] in stops]
        wrong = [j for route, j in unique.items() if route[-1] not in stops]
        for pos in right:
            for neg in wrong:
                tags = pair_tags(group[pos].route, group[neg].route, stops, observations)
                if not pos:
                    tags.append("preserve_default")
                if not neg:
                    tags.append("replace_default")
                    if likelihood[i][pos] < likelihood[i][0]:
                        tags.append("lower_probability")
                    if len(right) == 1:
                        tags.append("only_alternative")
                if tags:
                    stats.update(tags)
                    rows.append((i, pos, neg, len(tags)))
                    if audit and len(examples) < 8:
                        examples.append(dict(owner=i, positive=pos, negative=neg, tags=tags,
                                             mean_logp=[likelihood[i][pos], likelihood[i][neg]]))
    stats.update(hard_pairs=len(rows))
    return rows, examples


def pair_loss(logits, rows):
    if not rows:
        return logits.new_zeros(())
    owners, pos, neg, weight = torch.tensor(rows, device=logits.device).T
    penalty = F.softplus(logits[owners, neg].float()-logits[owners, pos].float())
    # Normalize within instructions so a large set of negatives is not a
    # reason to systematically replace or protect the greedy proposal.
    sums = penalty.new_zeros(len(logits)).scatter_add_(0, owners, weight.float())
    return (penalty * weight / sums[owners]).sum() / (sums > 0).sum().clamp_min(1)


def pack(state, tasks):
    owners = torch.tensor([t.owner for t in tasks], device=state.here.device)
    seqs = [owners.new_tensor([state.index.column[p] for p in t.prefix]) for t in tasks]
    return owners, pad_sequence(seqs, batch_first=True, padding_value=-1)


@dataclass(frozen=True)
class Arrival:
    owner: int
    slot: int
    prefix: tuple
    spent: int


def arrival_pairs(index, starts, groups, stops, scores, budget):
    """One verified STOP comparison per instruction, using pre-update choices.

    A failed walk can supply both examples. Only committed keypoints are
    eligible. No target for movement is inferred from a negative outcome.
    """
    if len(starts) != len(groups) or scores.shape != (len(groups), 5) or not scores.isfinite().all():
        raise ValueError("Unmatched arrival scores")
    ranks = scores.detach().argsort(dim=1, descending=True, stable=True).tolist()
    counts = Counter(arrival_seen=len(groups))
    pairs = []
    for i, (start, group, rank) in enumerate(zip(starts, groups, ranks, strict=True)):
        accepted = stops[start.eid]
        if not accepted or len(group) != 5 or any(
                not g.complete or g.route[0] != start.node or len(g.route)-1 > budget
                or g.route[-1] != (g.points[-1] if g.points else start.node) for g in group):
            raise ValueError("Unverified arrival group")
        hit = [g.route[-1] in accepted for g in group]
        good = next((j for j in rank if hit[j] and group[j].points), None)
        for j in rank:
            failed = group[j]
            if hit[j] or not failed.points or len(failed.route)-1 == budget:
                continue
            # Prefer the last actual opportunity on the mistaken walk. Do
            # not shorten any walk that eventually stops successfully.
            k = next((n for n in range(len(failed.points)-1, 0, -1)
                      if failed.points[n-1] in accepted), None)
            if k is not None:
                pos = Arrival(i, j, failed.points[:k], boundaries(index, failed)[k])
                counts.update(arrival_passed=1)
            elif good is not None:
                pos = Arrival(i, good, group[good].points, len(group[good].route)-1)
            else:
                continue
            neg = Arrival(i, j, failed.points, len(failed.route)-1)
            pairs.append((pos, neg))
            counts.update(dagger=1, arrival_protect=int(hit[rank[0]]), arrival_fix=int(not hit[rank[0]]),
                          arrival_selected=int(j == rank[0]), arrival_single=int(sum(hit) == 1))
            break
        else:
            counts.update(arrival_skipped=1)
    return pairs, counts


def arrival_columns(pairs, features, index):
    """Locate each arrival by its physical edge depth in that candidate's trie."""
    if not pairs:
        return None
    cols, ancestors, last = features[:3]
    row, slot, depth, site = cols.new_tensor([
        (p.owner, p.slot, p.spent, index.column[p.prefix[-1]]) for pair in pairs for p in pair
    ]).T
    branch = ancestors[row, last[row, slot]]
    at_depth = branch & (branch.long().cumsum(1) == depth[:, None]+1)
    pos = at_depth.long().argmax(1)
    if not (at_depth.any(1) & (cols[row, pos] == site)).all():
        raise ValueError("Wrong physical history for STOP supervision")
    return row, pos


def arrival_loss(evidence, batch_size):
    """Contrast success with failure without labelling a particular continuation."""
    positive, negative = evidence.float().view(-1, 2).unbind(1)
    return F.softplus(negative - positive).sum() / batch_size


def learn_arrivals(net, state, pairs, counts, audit):
    proof = dict(counts=dict(counts))
    if not pairs:
        return state.task.new_zeros(()), proof
    tasks = [p for pair in pairs for p in pair]
    owner, prefix = pack(state, tasks)
    task, left, here = net.progress(state, owner, prefix, (prefix >= 0).sum(1))
    evidence = net.arrival_evidence(state, owner, task)
    loss = arrival_loss(evidence, len(state.here))
    if audit:
        if (here.tolist() != [state.index.column[p.prefix[-1]] for p in tasks]
                or left.tolist() != [net.budget-p.spent for p in tasks] or not torch.isfinite(loss)):
            raise ValueError("Arrival state did not replay its committed prefix")
        proof.update(arrivals=[asdict(p) for p in tasks], evidence=evidence.detach().tolist(),
                     arrival_loss=float(loss.detach()))
    return DAGGER_WEIGHT * loss, proof


def local_policy(net, state, owners, prefix, nearby, gen, *, sample):
    """P(STOP) and P(GO) P(next | GO, draft) given only the committed prefix.

    Each branch at this fork sees the same provisional horizon, sampled
    conditional on continuing. The horizon is discarded on arrival.
    """
    if net.training:
        raise ValueError("Branch sampling requires dropout off")
    done = (prefix >= 0).sum(1)
    task, left, here = net.progress(state, owners, prefix, done)
    counts, depth = net.distribution(state, owners, task, done, left, here)
    halt = torch.arange(counts.size(1), device=owners.device) == done[:, None]
    longer = counts.masked_fill(halt, -torch.inf)
    mobile = longer.isfinite().any(1)
    # A forced STOP has no gradient or spurious choices.
    safe = longer.masked_fill(~mobile[:, None], 0.)
    if sample:
        horizon = torch.multinomial(safe.detach().softmax(1), 1, generator=gen).flatten()
    else:
        horizon = safe.detach().argmax(1)
    horizon = torch.where(mobile, horizon, done+1)
    width = int(horizon.max())
    tokens = F.pad(prefix, (0, width-prefix.size(1)), value=-1)
    # All non-key tensors remain in original batch order. One key bank per
    # selected row, also when the same instruction has multiple recoveries.
    view = replace(state, keys=state.keys[owners])
    points = net.denoise(view, owners, 1, task, tokens, horizon, done, depth, left,
                         nearby, pg.EXPLORATION_TEMP if sample else pg.MASS_TEMP,
                         recompute=torch.is_grad_enabled() and tokens.numel()*depth.size(1) > 800_000)
    feasible = (depth > 0) & (depth <= left[:, None])
    points = points.masked_fill(~feasible, -torch.inf)
    points = points.masked_fill(~mobile[:, None], 0.)
    go = safe.logsumexp(1).masked_fill(~mobile, -torch.inf)
    stop = counts.gather(1, done[:, None])
    logp = torch.cat((stop, go[:, None]+points.log_softmax(1)), 1).log_softmax(1)
    return logp, here, left


def expert_loss(logp, tasks, index, *, min_count=1):
    # Negative log mass of the whole verified set. Do not contrast one
    # legitimate next point against another or teach a synthetic shortcut.
    targets = [([0] if t.stop else [1+index.column[u] for u in t.targets]) for t in tasks]
    width = max(1, max(map(len, targets)))
    chosen = torch.tensor([row+[-1]*(width-len(row)) for row in targets], device=logp.device)
    selected = logp.gather(1, chosen.clamp_min(0)).masked_fill(chosen < 0, -torch.inf)
    valid = selected.isfinite().any(1)
    # Do not backpropagate through a logsumexp row of all -inf.
    loss = -selected.masked_fill(~valid[:, None], 0.).logsumexp(1)
    return loss.masked_fill(~valid, 0.).sum()/valid.sum().clamp_min(min_count), valid


def peer_contrast(logp, forks, index):
    """Compare only the failed dispatch to the set of successful alternatives."""
    def action(point):
        return 0 if point is None else 1+index.column[point]

    targets = [[0] if f.decision.stop else list(map(action, f.decision.targets)) for f in forks]
    rejected = [action(f.rejected) for f in forks]
    if any(not t or r in t for t, r in zip(targets, rejected, strict=True)):
        raise ValueError("Contradictory peer alternatives")
    width = max(map(len, targets))
    cols = torch.tensor([t+[-1]*(width-len(t)) for t in targets], device=logp.device)
    positive = logp.gather(1, cols.clamp_min(0)).masked_fill(cols < 0, -torch.inf)
    negative = logp.gather(1, torch.tensor(rejected, device=logp.device)[:, None]).flatten()
    valid = positive.isfinite().any(1) & negative.isfinite()
    # No gradient through unsupported actions, including an all-masked set.
    winner = positive.masked_fill(~valid[:, None], 0.).logsumexp(1)
    margin = negative.masked_fill(~valid, 0.) - winner
    loss = F.softplus(margin).masked_fill(~valid, 0.).sum()/valid.sum().clamp_min(1)
    return loss, valid


def learn_from_peers(net, state, batch, groups, stats, audit):
    forks = peer_forks(state.index, batch, groups, net.budget, stats)
    if not forks:
        return state.joint_words.new_zeros(()), None
    tasks = [f.decision for f in forks]
    owners, prefix = pack(state, tasks)
    policy, here, left = local_policy(net, state, owners, prefix, state.geometry[1], None, sample=False)
    loss, used = peer_contrast(policy.float(), forks, state.index)
    valid = used.tolist()
    kept = [f for f, ok in zip(forks, valid, strict=True) if ok]
    stats.update(peer_used=len(kept), peer_masked=len(tasks)-len(kept),
                 peer_after_start=sum(bool(f.decision.prefix) for f in kept),
                 peer_interior=sum(f.decision.split > f.decision.spent for f in kept),
                 peer_stop=sum(f.decision.stop for f in kept),
                 peer_go=sum(f.rejected is None for f in kept))
    proof = None
    if audit:
        if (not torch.isfinite(loss) or here.tolist() != [state.index.column[t.at] for t in tasks]
                or left.tolist() != [net.budget-t.spent for t in tasks]):
            raise ValueError("Invalid peer decision, pose or budget")
        grad, = torch.autograd.grad(loss, state.joint_words, retain_graph=True)
        norm = float(grad.float().norm())
        if not math.isfinite(norm) or (kept and not norm):
            raise ValueError("Missing peer gradient")
        proof = dict(forks=[asdict(f) for f in forks], used=valid, loss=float(loss.detach()),
                     grad_norm=norm)
    return PEER_WEIGHT * loss, proof


def different_actions(logp, gen):
    """Draw a slate without replacement. A short feasible set stays short."""
    noise = torch.empty_like(logp).exponential_(generator=gen).log()
    value, choice = (logp.detach()-noise).topk(min(BRANCHES, logp.size(1)), 1)
    return choice, value.isfinite()


@torch.no_grad()
def finish_routes(net, state, owners, prefix, actions, active, nearby, gen, *, repeats=CONTINUATIONS):
    """Independently replan after the forced action. No label enters the rollout."""
    n, k = actions.shape
    copies = k * repeats
    task_ids = owners.repeat_interleave(copies)
    history = prefix.repeat_interleave(copies, 0)
    count = (history >= 0).sum(1)
    here = state.here[task_ids]
    if history.size(1):
        last = history.gather(1, (count-1).clamp_min(0)[:, None]).flatten()
        here = torch.where(count > 0, last, here)
    choices = actions.flatten().repeat_interleave(repeats)
    live = active.flatten().repeat_interleave(repeats) & (choices != 0)
    index = live.nonzero().flatten()
    history = F.pad(history, (0, net.budget-history.size(1)), value=-1)
    while index.numel():
        here[index] = choices[index]-1
        history[index, count[index]] = here[index]
        count[index] += 1
        index = index[count[index] < net.budget]
        if not index.numel():
            break
        width = int(count[index].max())
        logp, _, _ = local_policy(net, state, task_ids[index], history[index, :width],
                                   nearby, gen, sample=True)
        draw = torch.multinomial(logp.exp(), 1, generator=gen).flatten()
        choices[index] = draw
        index = index[draw != 0]
    return here.view(n, k, repeats), history.view(n, k, repeats, -1)


def group_loss(logp, choice, active, hits):
    """Single on-policy update, assigning credit to the fork action alone."""
    rewards = 2*hits.float().mean(-1)-1
    count = active.sum(1, keepdim=True).clamp_min(1)
    mean = (rewards * active).sum(1, keepdim=True) / count
    centered = (rewards-mean).masked_fill(~active, 0.)
    deviation = (centered.square().sum(1, keepdim=True)/count).sqrt()
    advantage = (centered / deviation.clamp_min(1.e-4)).detach()
    informative = deviation.flatten() > 1.e-6
    selected = logp.gather(1, choice).masked_fill(~active, 0.)
    ratio = (selected-selected.detach()).exp()
    per_state = -(ratio*advantage).sum(1)/count.flatten()
    return per_state.sum()/informative.sum().clamp_min(1), advantage, informative


def omitted_stop_credit(logp, choice, active, hits, stop_here):
    """Compare stopping now with the observed movement slate if STOP was not drawn.

    A fixed prefix determines the exact STOP outcome. Keep the original four
    draws and the relative movement gradients. For a movement-only slate their
    common log P(GO) gradient cancels. Integrate over the binary decision here,
    using the empirical mean of the distinct movements for the GO return.
    Neither the sampled actions nor their continuation rewards are changed.
    """
    moves = active & (choice != 0)
    omitted = moves.any(1) & ~((choice == 0) & active).any(1)
    p = logp[:, 0].float().exp()
    move_reward = 2 * hits.float().mean(-1) - 1
    go = (move_reward * moves).sum(1) / moves.sum(1).clamp_min(1)
    gap = (2 * stop_here.float() - 1 - go).masked_fill(~omitted, 0.).detach()
    # Differentiate the expected signed return, without adding a constant to
    # the logged policy loss. A tie or an already sampled STOP gives zero.
    return -((p - p.detach()) * gap).mean(), gap


def branch_outcomes(choice, active, hits, informative, trusted, stop_here, gap=None):
    """Count direct STOP credit and missed comparisons after sampling, without changing rewards."""
    failures = ~hits.any((1, 2))
    sampled = ((choice == 0) & active).any(1)
    # STOP is deterministic at a fixed prefix. With only movement draws,
    # the common log P(GO) coefficient sums to zero after group centering.
    different = ((hits != stop_here[:, None, None]) & active[..., None]).any((1, 2))
    metrics = dict(
        gradient_batches=informative.any(), alternatives=active.sum(), successes=hits.sum(),
        informative=informative.sum(), all_failed=failures.sum(), fallback=(failures & trusted).sum(),
        skipped=(failures & ~trusted).sum(), stop_sampled=sampled.sum(),
        stop_promoted=(sampled & informative & stop_here).sum(),
        stop_discouraged=(sampled & informative & ~stop_here).sum(),
        moves_only_informative=(~sampled & informative).sum(),
        missed_valid_stop=(~sampled & stop_here & different).sum(),
        missed_invalid_stop=(~sampled & ~stop_here & different).sum(),
        all_failed_at_valid_stop=(failures & stop_here).sum(),
    )
    if gap is not None:
        extra = gap != 0
        metrics.update(stop_extra_positive=(gap > 0).sum(), stop_extra_negative=(gap < 0).sum(),
                       stop_only_signal=(extra & ~informative).sum(),
                       stop_only_win=(failures & extra).sum(),
                       skipped=(failures & ~trusted & ~extra).sum(),
                       gradient_batches=(informative | extra).any())
    # One device transfer for all counters. No extra navigation or policy calls.
    result = dict(zip(metrics, torch.stack(tuple(metrics.values())).tolist(), strict=True))
    if gap is not None:
        result["stop_checked"] = len(active)
    result["continuations"] = result["alternatives"] * CONTINUATIONS
    return result


def branches(net, state, tasks, accepted, nearby, gen, counts, audit, *, compare_stop=False):
    owner, prefix = pack(state, tasks)
    logp, here, left = local_policy(net, state, owner, prefix, nearby, gen, sample=True)
    choice, active = different_actions(logp, gen)
    ends, histories = finish_routes(net, state, owner, prefix, choice, active, nearby, gen)
    allowed = torch.zeros((len(tasks), logp.size(1)-1), device=owner.device, dtype=torch.bool)
    valid = [(i, state.index.column[u]) for i, task in enumerate(tasks) for u in accepted[task.owner]]
    r, c = owner.new_tensor(valid).T
    allowed[r, c] = True
    hits = allowed[torch.arange(len(tasks), device=owner.device)[:, None, None], ends] & active[..., None]
    loss, advantage, informative = group_loss(logp, choice, active, hits)
    trusted = owner.new_tensor([t.trusted for t in tasks]).bool()
    stop_here = allowed.gather(1, here[:, None]).flatten()
    gap = None
    if compare_stop:
        stop_loss, gap = omitted_stop_credit(logp, choice, active, hits, stop_here)
        loss = loss + stop_loss
    counts.update(branch_batches=1, forks=len(tasks), after_start=sum(bool(t.prefix) for t in tasks),
                  **branch_outcomes(choice, active, hits, informative, trusted, stop_here, gap))
    proof = {}
    if audit:
        failures = ~hits.any((1, 2))
        if (not torch.isfinite(loss) or not torch.isfinite(advantage).all()
                or (advantage[failures] != 0).any() or not logp.requires_grad):
            raise ValueError("Invalid policy credit")
        proof = dict(decisions=[asdict(t) for t in tasks], prefix=prefix.tolist(),
                     stop_here=stop_here.tolist(),
                     here=here.tolist(), left=left.tolist(), action_columns=(choice-1).tolist(),
                     active=active.tolist(), terminal_columns=ends.tolist(), hits=hits.tolist(),
                     advantage=advantage.tolist(), suffix_grad=histories.requires_grad)
        if compare_stop:
            proof.update(stop_gap=gap.tolist(), stop_probability=logp[:, 0].detach().exp().tolist())
        # Re-execute each sampled plan on the host, independently of tensor
        # indexing, budget accounting, and the vectorized STOP reward.
        from keypoint_ranking import expand
        for i, task in enumerate(tasks):
            start = int(state.index.rows[int(state.here[task.owner])])
            if proof["stop_here"][i] != (task.at in accepted[task.owner]):
                raise ValueError("STOP reward does not match the actual arrival")
            for j in range(choice.size(1)):
                if not proof["active"][i][j]:
                    continue
                col = proof["action_columns"][i][j]
                for k, route in enumerate(histories[i, j].tolist()):
                    plan = tuple(int(state.index.rows[u]) for u in route if u >= 0)
                    replay = expand(state.index, start, plan, net.budget)
                    expected = task.prefix + ((int(state.index.rows[col]),) if col >= 0 else ())
                    if (not replay.complete or plan[:len(expected)] != expected
                            or (col < 0 and plan != task.prefix)
                            or state.index.column[replay.route[-1]] != proof["terminal_columns"][i][j][k]
                            or (replay.route[-1] in accepted[task.owner]) != proof["hits"][i][j][k]):
                        raise ValueError("Counterfactual rollout disagrees with the executor")
    return loss, proof


def learn(net, state, batch, groups, scores, seed, step, stats, audit, *, objectives):
    """Aggregate online states into this update, retaining the full clean replay."""
    if not (objectives.dagger or objectives.grpo):
        raise ValueError("No decision objective enabled")
    if len(batch.rows) != len(groups) or len(groups) != len(scores):
        raise ValueError("Unmatched decision contexts")
    if objectives.paired:
        from keypoint_paired import learn as learn_paired
        return learn_paired(net, state, batch, groups, scores, seed, stats, audit)
    rng = random.Random(seed)
    counts = Counter()
    ranks = net.selection_scores(scores.detach()).argsort(1, descending=True).tolist()
    accepted = [set(r["stops"]) for r in batch.rows]
    labels = batch.labels.tolist() if objectives.selected_only and batch.labels is not None else None
    tasks = []
    for i, (group, stops, row) in enumerate(zip(groups, accepted, batch.rows, strict=True)):
        if row["eid"] != batch.starts[i].eid or not stops:
            raise ValueError("Unmatched task or missing training outcome")
        good = [q for q in group if q.route[-1] in stops]
        failures = [j for j in ranks[i] if group[j].route[-1] not in stops]
        if objectives.selected_only:
            counts.update(screened=1)
            if labels is None:
                counts.update(without_demo=1)
                continue
            if ranks[i][0] not in failures or 0 not in failures:
                counts.update(protected=1)
                continue
        if not failures:
            continue
        # Replay what the selector actually got wrong. If it was right,
        # include greedy errors and other plausible distractors.
        j = failures[0] if ranks[i][0] in failures or 0 not in failures else 0
        bad = group[j]
        demo = row["route"] if batch.labels is not None else ()
        found = corrections(state.index, i, bad, good, demo, stops, net.budget)
        if not demo and not found[0].trusted and bad.points:
            # No credible rejoin. Compare continuations at a visited state
            # using only the final outcome, without making up a teacher.
            k = rng.randrange(len(bad.points))
            edge = boundaries(state.index, bad)[k]
            found = [Decision(i, bad.points[:k], bad.route[edge], edge, edge)]
        counts.update(failed_routes=1, selected_wrong=int(j == ranks[i][0]),
                      interior=int(found[0].split > found[0].spent))
        if objectives.selected_only:
            anchors = [int(state.index.rows[col]) for col in labels[i] if col >= 0]
            filtered = narrow_expert(found, bad, good, anchors)
            counts.update(discarded_states=len(found)-len(filtered))
            found = filtered
        tasks.extend(found)
    proof, result = {}, scores.new_zeros(())
    if audit and objectives.selected_only:
        proof["selected_slots"] = [r[0] for r in ranks]
    # Every trusted prefix is supervised, including an all-failed group.
    # No advantage or alternate expert is fabricated for untrusted rows.
    candidates = [t for t in tasks if len(t.prefix) < net.budget and t.spent < net.budget]
    if not objectives.dagger:
        # Use the same location selection rule, but no expert target, gradient
        # or all-failed fallback may enter a GRPO-only update.
        candidates = [replace(t, targets=(), stop=False) for t in candidates]
    teacher = [t for t in candidates if t.trusted]
    gen = torch.Generator(device=state.here.device).manual_seed(seed+12037)
    if teacher:
        owner, prefix = pack(state, teacher)
        policy, here, left = local_policy(net, state, owner, prefix, state.geometry[1], gen, sample=False)
        dagger, valid = expert_loss(policy, teacher, state.index,
                                    min_count=len(groups) if objectives.selected_only else 1)
        actual = valid.tolist()
        counts.update(dagger=sum(actual), unsupported=len(valid)-sum(actual),
                      dagger_stop=sum(t.stop and v for t, v in zip(teacher, actual)),
                      alternatives_taught=sum(len(t.targets) > 1 and v for t, v in zip(teacher, actual)),
                      recovery=sum(t.recovery and v for t, v in zip(teacher, actual)))
        result = result + DAGGER_WEIGHT * dagger
        if not all(actual):
            # Hard feasibility masks (including the proposed horizon) can
            # exclude an otherwise valid site. Never claim it as fallback.
            dropped = {t for t, ok in zip(teacher, actual) if not ok}
            candidates = [replace(t, targets=(), stop=False) if t in dropped else t for t in candidates]
        if audit:
            if (not torch.isfinite(dagger) or here.tolist() != [state.index.column[t.at] for t in teacher]
                    or left.tolist() != [net.budget-t.spent for t in teacher]):
                raise ValueError("Invalid expert, prefix position or remaining distance")
            proof.update(expert=[asdict(t) for t in teacher], used=actual, dagger=float(dagger.detach()))
    if objectives.grpo and candidates and (step-1) % INTERVAL == 0:
        # Prefer branches after actual motion. Do not let frequent first
        # moves crowd out recoveries or reward multiple copies of one state.
        rng.shuffle(candidates)
        later = [t for t in candidates if t.prefix]
        selected = later[:FORKS//2]
        selected += [t for t in candidates if t not in selected][:FORKS-len(selected)]
        pg_loss, trace = branches(net, state, selected, accepted, state.geometry[1],
                                  gen, counts, audit, compare_stop=objectives.compare_stop)
        result = result + GRPO_WEIGHT * pg_loss
        if audit:
            proof.update(branches=trace)
    stats.update(counts)
    return result, dict(**proof, counts=dict(counts))
