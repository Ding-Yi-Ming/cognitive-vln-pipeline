from math import dist, exp, isfinite


def exact_dtw(location, reference):
    previous = [0.0] + [float("inf")] * len(reference)
    for point in location:
        row = [float("inf")]
        for j, target in enumerate(reference, start=1):
            row.append(dist(point, target) + min(row[-1], previous[j], previous[j - 1]))
        previous = row
    return previous[-1]


def navigation_metrics(steps, stopped, shortest, error, reference, radius=3.0):
    if not steps or not reference or not isfinite(shortest) or radius <= 0:
        raise ValueError("metrics require finite start geodesic and nonempty reference/trajectory")
    length = 0.0
    locations = []
    for step in steps:
        point = step["position"]
        if not locations or point != locations[-1]:
            if locations:
                length += dist(locations[-1], point)
            locations.append(point)
    success = int(stopped and error < radius)
    denom = max(length, shortest)
    ndtw = exp(-exact_dtw(locations, reference) / (len(reference) * radius))
    collision_count = sum(x.get("collided", False) for x in steps)
    actions = len(steps) - 1
    return {"sr": success, "spl": success * (shortest / denom if denom else 1.0),
            "ne_m": error if isfinite(error) else None, "ndtw": ndtw, "sdtw": success * ndtw,
            "path_m": length, "action_count": actions, "stop_count": int(stopped),
            "collision_count": collision_count, "collision_rate": collision_count / max(1, actions)}
