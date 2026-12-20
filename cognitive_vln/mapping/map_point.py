"""Bind a GPT click on the live sensor map to a measured, reachable grid cell."""
from math import floor

from .frontier import next_route_angle, route_points

MAP_TARGET = "map_point"


def map_projection(layer, origin, scale, size, position):
    """Use the exact displayed pixel rectangle, including its non-map footer."""
    width, height = map(int, size)
    return {"layer": int(layer), "origin": list(map(int, origin)), "pixels_per_cell": int(scale),
            "width": width, "height": height, "map_height": height - 28,
            "robot_uv": [round(float(position[0]) / width, 5), round(float(position[1]) / height, 5)]}


def point_target(projection, uv, layers, graph, position, forward, permitted):
    """Never snap a chosen destination across a wall or to another layer."""
    layer = next((f for f in layers if f.id == projection["layer"]), None)
    x, y = uv[0] * projection["width"], uv[1] * projection["height"]
    if layer is None or not (0 <= x < projection["width"] and 0 <= y < projection["map_height"]):
        raise ValueError("navigation.map_point is outside the displayed map or in its legend")
    scale = projection["pixels_per_cell"]
    cell = tuple(floor(pixel / scale) + start - int(offset)
                 for pixel, start, offset in zip((x, y), projection["origin"], layer.origin))
    costs, parents = graph
    key = (layer.id, cell)
    if not layer.contains(cell) or layer.contains(cell, layer.blocked) or key not in costs:
        raise ValueError("navigation.map_point lacks a connected measured route. Choose green floor on the visible layer.")
    goal = layer.xyz(cell)
    if costs[key] <= .22:
        raise ValueError("navigation.map_point is already within reach. Inspect here or choose a different point.")
    path = route_points(layers, parents, key)
    if next_route_angle(position, forward, path, permitted) is None:
        raise ValueError("navigation.map_point has no safe first step. Reconsider the route or inspect from here.")
    return {"id": MAP_TARGET, "kind": MAP_TARGET, "floor_id": int(layer.id), "position": goal,
            "known_path_distance_m": float(costs[key]), "map_point": list(uv)}


def bind_point(request, uv, resolve):
    if uv is None:
        return request
    if resolve is None or not request.get("map_selection"):
        raise ValueError("navigation.map_point is unavailable on this view")
    target = resolve(uv)
    return {**request, "navigation_targets": [*request.get("navigation_targets", []), target]}
