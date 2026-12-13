"""Select a predeclared subset without changing simulator or task identity."""


def selected_episodes(episodes, ids):
    if ids is None:
        return episodes
    requested = set(ids)
    rows = [e for e in episodes if e["id"] in requested]
    if not ids or len(requested) != len(ids) or len(rows) != len(ids) or {e["id"] for e in rows} != requested:
        raise ValueError("require unique episode IDs from this scene")
    return rows


def route_groups(episodes, mapping, *, development_ids=None, seed=0):
    """Partition an entire scene by trajectory before any instruction subsetting.

    If earlier development IDs are supplied, reserve their siblings as well.
    Otherwise hold out one fifth of eligible routes, independent of input order.
    """
    from random import Random

    by_id = {str(e["id"]): str(e["trajectory_id"]) for e in episodes}
    if len(by_id) != len(episodes):
        raise ValueError("duplicate episode ID")
    mapped = set()
    for row in mapping:
        key = str(row["id"])
        route = str(row["trajectory_id"]) if "trajectory_id" in row else by_id.get(key)
        if route is None or (key in by_id and route != by_id[key]):
            raise ValueError("unresolved or inconsistent mapping trajectory")
        mapped.add(route)
    eligible = set(by_id.values()) - mapped
    if len(eligible) < 2:
        raise ValueError("need at least two non-mapping trajectories")
    if development_ids is not None:
        selected = selected_episodes(episodes, list(development_ids))
        dev = {by_id[str(e["id"])] for e in selected}
        if not dev < eligible:
            raise ValueError("development overlaps mapping or leaves no validation routes")
    else:
        valid = Random(seed).sample(sorted(eligible), max(1, round(len(eligible)/5)))
        dev = eligible.difference(valid)
    return {name: [e for e in episodes if by_id[str(e["id"])] in group]
            for name, group in (("mapping", mapped), ("development", dev), ("validation", eligible-dev))}
