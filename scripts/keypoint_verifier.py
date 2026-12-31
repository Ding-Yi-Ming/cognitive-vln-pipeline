"""Verify a rolling plan by walking its executed edges, with no goal input."""

from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from keypoint_comparison import EndpointCritic, site_table
from keypoint_ranking import Proposal, ranking_loss, targets
from keypoint_world import frame_vector, prepare_scene


def fit_selection(logits, hits, keep):
    """Fit the relative reliability of the walker and the greedy policy.

    Every training instruction gets one vote split among all distinct pairs
    with different outcomes. The two inputs are the STOP logit and whether
    the route was proposed by greedy decoding. No validation data, distance,
    route annotations or handcrafted override threshold are used.
    """
    if logits.ndim != 2 or logits.shape != hits.shape or logits.shape != keep.shape:
        raise ValueError("Mismatched training proposals")
    if keep.dtype != torch.bool or not logits.isfinite().all():
        raise ValueError("Non-finite selection examples or invalid mask")
    positive, negative = keep & hits.bool(), keep & ~hits.bool()
    pairs = positive[:, :, None] & negative[:, None, :]
    n = pairs.sum((1, 2))
    if not n.any():
        raise ValueError("No mixed training outcomes for selection")
    owner, good, bad = pairs.nonzero(as_tuple=True)
    delta = torch.stack((logits[owner, good] - logits[owner, bad],
                         (good == 0).long() - (bad == 0).long()), -1).double()
    weight = n[owner].double().reciprocal()
    # Two-variable logistic regression with unit L2 regularization. There
    # is no intercept in a comparison between two interchangeable options.
    eye = torch.eye(2, dtype=torch.double, device=delta.device)
    beta = delta.new_zeros(2)
    for _ in range(16):
        p = (-delta @ beta).sigmoid()
        gradient = delta.T @ (weight * p) - beta
        curvature = delta.T @ ((weight * p * (1 - p))[:, None] * delta) + eye
        beta += torch.linalg.solve(curvature, gradient)
    if not beta.isfinite().all():
        raise ValueError("Invalid comparison coefficients")
    return beta.float(), dict(examples=len(n), mixed=int((n > 0).sum()), pairs=len(owner),
                              coefficients=beta.float().tolist())


def prefix_tree(index, groups, starts, device):
    """Share a state up to the last common edge, never after reconvergence.

    'parent' is local to a task's tree. Each query can see just its own
    ancestors and itself, irrespective of candidate order or the other walks.
    """
    trees = []
    for group, start in zip(groups, starts, strict=True):
        children = {}
        nodes, parents, ends = [index.column[start.node]], [0], []
        for plan in group:
            if not plan.route or plan.route[0] != start.node:
                raise ValueError("Candidate belongs to a different departure")
            parent = 0
            for row in plan.route[1:]:
                key = parent, row
                if key not in children:
                    children[key] = len(nodes)
                    nodes.append(index.column[row])
                    parents.append(parent)
                parent = children[key]
            ends.append(parent)
        trees.append((nodes, parents, ends))

    size = max(len(t[0]) for t in trees)
    columns = np.zeros((len(trees), size), dtype=np.int64)
    previous = np.zeros_like(columns)
    ancestors = np.zeros((*columns.shape, size), dtype=bool)
    for i, (nodes, parents, _) in enumerate(trees):
        columns[i, :len(nodes)] = nodes
        previous[i, :len(nodes)] = parents
        for j, p in enumerate(parents):
            ancestors[i, j] = ancestors[i, p]
            ancestors[i, j, j] = True
    last = np.asarray([t[2] for t in trees], dtype=np.int64)
    return tuple(torch.from_numpy(x).to(device, non_blocking=True)
                 for x in (columns, previous, ancestors, last))


@torch.no_grad()
def evidence(m, rotation, cols, parent, ancestors):
    """Arrive in the previous egocentric frame, then look around in the new one."""
    if not hasattr(m.index, "_route_observations"):
        m.index._route_observations = prepare_scene(m)
    batch = torch.arange(len(cols), device=cols.device)[:, None]
    pos = m.xyz[m.rows[cols]].float()
    delta = pos - pos[batch, parent]
    xz = delta[..., :3:2].contiguous()
    first = -rotation[:, :3:2, 2].contiguous().float()
    initial = F.normalize(first, dim=-1)
    # Use the latest horizontal movement on this branch. Vertical edges
    # and the zero-edge STOP at departure preserve the prior heading.
    moved = xz.square().sum(-1) > 1.e-8
    ids = torch.arange(cols.size(1), device=cols.device)
    recent = (ancestors & moved[:, None]).long().mul_(ids).amax(-1)
    heading = torch.cat((initial[:, None], F.normalize(xz[:, 1:], dim=-1)), 1)[batch, recent]
    incoming = heading[batch, parent]
    motion = torch.cat((frame_vector(delta, incoming),
                        frame_vector(pos - pos[:, :1], initial[:, None])), -1)
    landmarks = m.index._route_observations[1][cols]
    relative = m.xyz[landmarks.clamp_min(0)].float() - pos[:, :, None]
    offsets = torch.cat((frame_vector(relative, heading[:, :, None]),
                         frame_vector(relative + delta[:, :, None], incoming[:, :, None])), -1)
    return motion, landmarks, offsets.masked_fill((landmarks < 0)[..., None], 0.)


def read_instances(query, items, seen):
    """Attend to the visible oriented objects or abstain with zero evidence.

    The place is already in the residual stream. Repeating it as a key makes
    its self-similarity dominate the weights even on a fully furnished map.
    A zero key and value also keep a geometry-only site well-defined.
    """
    values = F.pad(items, (0, 0, 1, 0))
    keys = F.layer_norm(values, (values.size(-1),))
    valid = F.pad(seen, (1, 0), value=True)
    # Every walk prefix has its own independent object set. CUDA's efficient
    # SDPA backward reserves ~4 GiB of scratch for 15 x 527 such one-query
    # heads. Tile the independent prefixes only, never the object softmax.
    width = max(1, 768 // max(1, len(query)))
    if torch.is_grad_enabled() and query.size(1) > width:
        return torch.cat([
            F.scaled_dot_product_attention(
                query[:, i:i+width, None], keys[:, i:i+width], values[:, i:i+width],
                valid[:, i:i+width, None]).squeeze(2)
            for i in range(0, query.size(1), width)
        ], 1)
    return F.scaled_dot_product_attention(
        query[:, :, None], keys, values, valid[:, :, None]).squeeze(2)


class RouteCritic(EndpointCritic):
    """Reuse the two trained blocks for grounding and causal history.

    Use what was already known at the preceding location and what the
    current edge reveals. No direct endpoint hidden state, proposed length,
    future path, teacher or outcome is an input. Score STOP at the last prefix.
    """

    route_verifier = True

    @staticmethod
    def inputs(state, groups, nearby, starts, *, owners=None):
        m = state.map_memory
        rows = slice(None) if owners is None else owners
        tree = prefix_tree(m.index, groups, starts, m.rows.device)
        cols, parent, ancestors, last = tree
        motion, landmarks, offsets = evidence(m, state.rotation[rows], cols, parent, ancestors)
        sites = site_table(m, nearby).descriptions
        objects = m.native[landmarks.clamp_min(0)].masked_fill((landmarks < 0)[..., None], 0.)
        # These map features predate sampling. The child sees the contextual
        # memory of the parent only. Siblings have identical prior knowledge.
        owner = torch.arange(len(state.here), device=cols.device)[rows]
        past = state.nodes[owner[:, None], cols.gather(1, parent)]
        return (cols, ancestors, last, state.joint_words[rows], state.valid[rows, 1:],
                sites, m.local[m.rows[cols]], motion, objects, offsets, landmarks >= 0,
                state.task[rows, 1:], past)

    def forward(self, cols, ancestors, last, words, visible, sites, local, motion,
                objects, offsets, seen, aligned_words, past, *, return_steps=False):
        task = self.words(words.float()) + aligned_words
        place = self.site(sites.float())[cols] + local + self.turn(motion) + past
        # Depth is measured on the physical path, never by the order of
        # proposals in the trie or the fraction of the route remaining.
        depth = ancestors.sum(-1) - 1
        freq = torch.arange(0, place.size(-1), 2, device=place.device) / place.size(-1)
        phase = depth[..., None] * (10000. ** -freq)
        pos = torch.stack((phase.sin(), phase.cos()), -1).flatten(-2).to(place.dtype)
        context = place + pos
        x = self.ground(context, task, visible[:, None])
        # Query with the instruction-conditioned update. Keep the spatial
        # residual intact even when there are no observable landmarks.
        items = objects + self.turn(offsets)
        attended = read_instances(self.compare.norm(x - context), items, seen)
        history = self.compare(x + local + attended, visible=ancestors)
        # A second read lets previously seen events change the word being checked.
        aligned = self.ground(history, task, visible[:, None])
        steps = self.predict(aligned).squeeze(-1).float()
        terminal = steps.gather(1, last)
        return (terminal, steps) if return_steps else terminal


def matched_walks(batches, memories, budget):
    """Pair training commands with the same pose and disjoint success sets.

    Both commands see the very same two walks, with opposite answers. Only
    genuine verified training walks are used. They never enter policy sampling.
    """
    poses = defaultdict(list)
    for b in batches:
        if b.labels is None:
            continue
        for start, row in zip(b.starts, b.rows, strict=True):
            poses[b.scene, start.node, tuple(start.rotation)].append(
                (start.eid, frozenset(row["stops"]), tuple(row["route"])))
    pairs = {}
    for (scene, node, _), tasks in poses.items():
        # Each instruction occurs at most once. Keep the two directions
        # equally represented even if paraphrase counts differ.
        pending = sorted(tasks)
        while pending:
            left = pending.pop()
            j = next((i for i, t in enumerate(pending) if left[1].isdisjoint(t[1])), None)
            if j is None:
                continue
            right = pending.pop(j)
            links = memories[scene].index.graph.links
            for _, accepted, route in (left, right):
                if (route[0] != node or route[-1] not in accepted or len(route) > budget + 1
                        or any(v not in links[u] for u, v in zip(route, route[1:]))):
                    raise ValueError("Unverified training walk in paired comparison")
            group = [Proposal(t[2][1:], t[2], True) for t in (left, right)]
            pairs[left[0]] = pairs[right[0]] = group
    return pairs


def prefix_labels(index, features, groups, starts, stops, keep):
    """Would STOP here succeed? A negative label says nothing about continuing."""
    cols, ancestors, last = features[:3]
    accepted = np.zeros((len(groups), len(index.rows)), dtype=bool)
    for i, start in enumerate(starts):
        accepted[i, [index.column[u] for u in stops[start.eid]]] = True
    success = torch.from_numpy(accepted).to(cols.device, non_blocking=True).gather(1, cols)
    complete = torch.tensor([[q.complete for q in g] for g in groups], device=cols.device)
    batch = torch.arange(len(cols), device=cols.device)[:, None]
    # The listwise objective has one vote per distinct endpoint. A different
    # walk to that same endpoint still has to learn the same STOP outcome.
    valid = (ancestors[batch, last] & complete[:, :, None]).any(1)
    covered = torch.zeros_like(cols).scatter_add_(1, last, keep.long())
    valid &= covered == 0
    return success, valid


def train_evidence(critic, state, batch, groups, stops, examples, pairs, audit):
    """Construct all labels after extracting the unlabelled observations."""
    features, truth, keep = examples[0]
    hit, valid = prefix_labels(state.index, features, groups, batch.starts, stops, keep)
    owners = [i for i, s in enumerate(batch.starts) if s.eid in pairs]
    extra = None
    if owners:
        starts = [batch.starts[i] for i in owners]
        alternatives = [pairs[s.eid] for s in starts]
        positive, both = targets(alternatives, starts, stops)
        if not both.all() or not (positive.sum(-1) == 1).all():
            raise ValueError("Pair is not an unambiguous instruction contrast")
        inputs = critic.inputs(state, alternatives, state.geometry[1], starts, owners=owners)
        extra = inputs, positive.to(hit.device), both.to(hit.device)
    proof = None
    if audit:
        cols, ancestors, last = features[:3]
        terminal = hit.gather(1, last)
        if not torch.equal(terminal[keep], truth.bool()[keep]):
            raise ValueError("Inconsistent physical STOP labels")
        # Reconstruct paths from exactly the ancestor mask the network saw.
        # This also catches row/column confusion and accidental sibling access.
        nodes = state.index.rows[cols[0].tolist()]
        histories = ancestors[0, last[0]].cpu().numpy()
        labels = hit[0].cpu().numpy()
        first = []
        for q, mask in zip(groups[0], histories, strict=True):
            route, success = nodes[mask].tolist(), labels[mask].tolist()
            if (tuple(route) != q.route
                    or success != [u in stops[batch.starts[0].eid] for u in q.route]):
                raise ValueError("Incorrect route history or intermediate STOP label")
            first.append(dict(route=route, success=success))
        proof = dict(prefixes=int(valid.sum()), successes=int((valid & hit).sum()),
                     paired=len(owners), words=list(features[3].shape), first=first,
                     own_with_parent=len(groups), shared_without_parent=len(examples[1][1]),
                     pairs_without_parent=len(owners))
    return (hit, valid, extra), proof


def choice_loss(logits, reference, truth, last, weights):
    """Fit the actual five-way choice. Preserve relative preferences of the parent."""
    if logits.ndim != 2 or logits.shape != truth.shape or logits.shape != last.shape:
        raise ValueError("Mismatched candidate axes")
    # Equal terminal trie indices mean identical *walks*. Two different
    # approaches to the same point can have different instruction evidence.
    order = torch.arange(logits.size(1), device=logits.device)
    repeated = ((last[..., None] == last[:, None, :]) & (order < order[:, None])).any(-1)
    valid = ~repeated
    hits = truth.bool() & valid
    mixed = hits.any(-1) & (valid & ~hits).any(-1)
    scale, prior = weights.detach().unbind()

    def calibrated(raw):
        return (scale * raw.float() + prior * (order == 0)).masked_fill(repeated, -torch.inf)

    score, base = calibrated(logits), calibrated(reference.detach())
    # No all-negative logsumexp and no 0 * infinity in the KL term.
    allowed = torch.where(mixed[:, None], hits, valid)
    loss = score.logsumexp(1) - score.masked_fill(~allowed, -torch.inf).logsumexp(1)
    logq = base.log_softmax(1).masked_fill(repeated, 0.)
    logp = score.log_softmax(1).masked_fill(repeated, 0.)
    keep = (base.softmax(1) * (logq-logp)).sum(1)
    total = (loss + keep).masked_fill(~mixed, 0.).sum() / mixed.sum().clamp_min(1)
    return total, mixed, valid, base.argmax(1), score.detach().argmax(1)


def fit_choices(critic, original, example, weights, counts, audit):
    features, truth, _ = example
    inputs = tuple(x.detach() for x in features)
    with torch.no_grad():
        base = original(*inputs)
    raw = critic(*inputs)
    loss, mixed, valid, first, current = choice_loss(raw, base, truth, features[2], weights)
    old = truth.gather(1, first[:, None]).flatten().bool()
    new = truth.gather(1, current[:, None]).flatten().bool()
    n, guard, rescued, broken, distinct = torch.stack(
        (mixed.sum(), (mixed & old).sum(), (~old & new).sum(), (old & ~new).sum(), valid.sum())).tolist()
    counts.update(choice_seen=len(truth), choice_mixed=n, choice_protect=guard, choice_fix=n-guard,
                  choice_won=rescued, choice_lost=broken, choice_distinct=distinct,
                  choice_updates=int(n > 0), choice_skipped_batches=int(n == 0))
    proof = None
    if audit:
        proof = dict(mixed=mixed.tolist(), distinct=valid.tolist(), reference=first.tolist(),
                     current=current.tolist(), weights=weights.tolist(), updated=n > 0)
    return loss, bool(n), proof


def verification_loss(critic, examples, supervision, detach, *, fork_pairs=None, capture=None,
                      arrivals=None):
    """Verify the deployed walk and learn a second reading of the same map.

    The real proposals and all their prefix STOP labels use the full input.
    On shared proposals and reciprocal tasks the common scorer must instead
    follow the words, motions, local map and objects without the policy's
    instruction-conditioned parent state. Keep those gradients in feedback.
    """
    hit, valid, extra = supervision

    def score(example, *, use_parent):
        features, truth, keep = example
        if not use_parent:
            # Replace only the last input. Keep the causal history inside
            # RouteCritic, including the start pose and every actual turn.
            features = (*features[:-1], torch.zeros_like(features[-1]))
        if detach:
            features = tuple(x.detach() for x in features)
        final, steps = critic(*features, return_steps=True)
        rank = ranking_loss(final, truth, keep, listwise=True)
        if use_parent and capture is not None:
            capture.append(final.detach())
        if use_parent and fork_pairs:
            from keypoint_decisions import HARD_WEIGHT, pair_loss
            rank = rank + HARD_WEIGHT * pair_loss(final, fork_pairs)
        return rank, steps

    own, steps = score(examples[0], use_parent=True)
    shared, _ = score(examples[1], use_parent=False)
    losses = F.binary_cross_entropy_with_logits(steps, hit.float(), reduction="none")
    # Normalize per instruction, so a long walk does not outweigh a short one.
    per_task = (losses * valid).sum(1) / valid.sum(1).clamp_min(1)
    loss = .5 * (own + shared) + .25 * per_task.mean()
    if arrivals is not None:
        from keypoint_decisions import HARD_WEIGHT, arrival_loss
        loss = loss + HARD_WEIGHT * arrival_loss(steps[arrivals], len(hit))
    if extra is not None:
        contrast, _ = score(extra, use_parent=False)
        loss = loss + contrast * (len(extra[1]) / len(hit))
    return loss
