"""Extract a start-reachable subgraph before any learned map computation."""

from collections import defaultdict
from copy import copy
from dataclasses import replace

import torch
from keypoint_model import GraphInputs
from keypoint_paths import PointIndex
from keypoint_plan import PlanEvaluation, run_plan

from cognitive_vln.static_map.data import KINDS, RELATIONS


def retained_rows(data, physical):
    """Follow ownership from reachable geometry, never through to more geometry."""
    kinds = data["node_kind"]
    ref = data["edge_references"]
    keep = torch.zeros_like(kinds, dtype=torch.bool)
    keep[list(physical)] = True
    geometry = kinds == KINDS.index("geometry")
    if not physical or (keep & ~geometry).any():
        raise ValueError("Invalid reachable geometry")
    if torch.equal(keep, geometry):
        # Also retain unassigned context in a building with only one component.
        return torch.arange(len(kinds))

    def edges(name):
        return ref["edge"][:, ref["rel"] == RELATIONS.index(name)]

    member, room = edges("membership")
    keep[room[keep[member]]] = True
    region, anchor = edges("region_anchor")
    keep[region[keep[anchor]]] = True
    # An object can have several real approaches. Keep only the approaches
    # anchored here. A shared object never authorizes a crossing.
    for name in ("approach_geometry", "object_anchor", "portal_geometry"):
        entity, node = edges(name)
        keep[entity[keep[node]]] = True
    obj, site = edges("object_approach")
    keep[obj[keep[site]]] = True
    # Context landmarks have no physical action of their own. Use the
    # recorded room only. Do not guess an owner from Euclidean proximity.
    keep[member[keep[room] & (kinds[member] == KINDS.index("object"))]] = True
    if keep[geometry].sum().item() != len(physical):
        raise ValueError("Semantic links changed the physical scope")
    return keep.nonzero().flatten()


def compact(base, graph, selected):
    """Reindex features and directed physical links, preserving external IDs."""
    if base.local is not None or base.native is not None or graph.ids != base.ids:
        raise ValueError("Slice the original graph before encoding")
    rows = selected.tolist()
    lookup = {u: i for i, u in enumerate(rows)}
    g = copy(graph)
    g.ids = [graph.ids[u] for u in rows]
    g.xyz = graph.xyz[rows]
    g.links = {
        lookup[u]: {lookup[v]: edge for v, edge in neighbors.items()}
        for u, neighbors in graph.links.items()
        if u in lookup
    }
    index = PointIndex(g)
    device = base.xyz.device
    idx = selected.to(device)
    remap = idx.new_full((len(base.ids),), -1)
    remap[idx] = torch.arange(len(idx), device=device)
    regions = remap[base.regions]
    rooms = regions >= 0
    links = remap[base.links]
    valid = (links >= 0).all(0)
    links = links[:, valid]
    passages = remap[base.passages]
    cropped = replace(
        base,
        ids=g.ids,
        index=index,
        rows=torch.as_tensor(index.rows, device=device),
        xyz=base.xyz[idx],
        kind=base.kind[idx],
        valid=base.valid[idx],
        flags=base.flags[idx],
        descriptions=base.descriptions[idx],
        approach=base.approach[idx],
        regions=regions[rooms],
        members=base.members[idx][:, rooms],
        links=links,
        link_features=base.link_features[valid],
        link_counts=torch.bincount(links[1], minlength=len(idx)),
        passages=passages[:, (passages >= 0).all(0)],
    )
    return cropped, lookup


class ReachableScene:
    """Reuse only within one scene and one immutable inference checkpoint."""

    def __init__(self, net, maps, scene):
        if net.training or maps.training or torch.is_grad_enabled():
            raise ValueError("Evaluation only")
        if scene not in maps.allowed | maps.unseen:
            raise ValueError("Unknown building")
        self.net = net
        self.maps = maps
        self.base = maps.memories[scene]
        self.data = GraphInputs(maps.config, scene).d
        self.cache = {}
        self.groups = {}

    def scope(self, node):
        if node not in self.groups:
            index = self.base.index
            reachable = index.accessible([node])[0]
            self.groups[node] = tuple(map(int, index.rows[reachable]))
        return self.groups[node]

    def encode(self, graph, scope):
        if scope not in self.cache:
            rows = retained_rows(self.data, scope)
            if len(rows) == len(graph.ids):
                memory = self.maps(self.base)
                lookup = {i: i for i in scope}
            else:
                sub, lookup = compact(self.base, graph, rows)
                with torch.autocast(
                    sub.xyz.device.type, enabled=sub.xyz.is_cuda, dtype=torch.bfloat16
                ):
                    native, local = self.maps.model(sub)
                memory = replace(sub, native=native, local=local)
            if [memory.ids[u] for u in memory.index.rows] != [
                graph.ids[u] for u in scope
            ]:
                raise ValueError("Reachable physical nodes changed")
            self.cache[scope] = self.net.encode(memory), lookup
        return self.cache[scope]


class ComponentEvaluation(PlanEvaluation):
    """Keep episode order and the original physical executor and success rule."""

    def encode(self, net, maps, scene):
        return ReachableScene(net, maps, scene)

    @staticmethod
    def rollout(net, scene, graph, starts, budget):
        groups = defaultdict(list)
        for i, start in enumerate(starts):
            groups[scene.scope(start.node)].append(i)
        results = [None] * len(starts)
        for scope, ids in groups.items():
            encoded, lookup = scene.encode(graph, scope)
            local = [replace(starts[i], node=lookup[starts[i].node]) for i in ids]
            memory = encoded.memory
            paths = run_plan(net, encoded, memory.index.graph, local, budget)
            for i, path in zip(ids, paths, strict=True):
                if path["nodes"][0] != graph.ids[starts[i].node]:
                    raise ValueError("Changed departure")
                path["scope"] = {
                    "geometry": len(scope),
                    "tokens": len(memory.ids),
                    "total_geometry": len(graph.links),
                    "total_tokens": len(graph.ids),
                }
                results[i] = path
        return results
