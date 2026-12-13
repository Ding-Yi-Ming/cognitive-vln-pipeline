"""Select a predeclared subset without changing simulator or task identity."""


def selected_episodes(episodes, ids):
    if ids is None:
        return episodes
    requested = set(ids)
    rows = [e for e in episodes if e["id"] in requested]
    if not ids or len(requested) != len(ids) or len(rows) != len(ids) or {e["id"] for e in rows} != requested:
        raise ValueError("require unique episode IDs from this scene")
    return rows
