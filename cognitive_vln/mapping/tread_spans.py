# Copyright (c) 2009 Mikko Mononen memon@inside.org
# Altered Python version of Recast rcBuildCompactHeightfield's walkable span
# connections, 9f4ce64458df. See pipeline/upstream_licenses/Recast.txt.
"""Local compact heightfield over the measured footprint of a native step."""
from math import ceil

import numpy as np

from .elevation import MAX_STEP_M, HEIGHT_QUANTUM_M, GROUND_TOLERANCE_M


def span_connections(spans, height, climb):
    """Recast four-way span links in integer voxels, including headroom."""
    links = {}
    for (x, z), column in spans.items():
        for base, top in column:
            neighbors = []
            for key in ((x-1,z), (x,z+1), (x+1,z), (x,z-1)):
                for other, ceiling in spans.get(key, ()):
                    bottom = max(base, other)
                    if min(top, ceiling)-bottom >= height and abs(other-base) <= climb:
                        neighbors.append((key, other))
                        break
            links[((x,z),base)] = neighbors
    return links


def tread_step(evidence, start, target, forbidden, *, landing_y=None):
    """Certify a continuous patch when a tread edge crosses the swept width.

    Split neighboring tread tops at their measured riser. A clearance-only
    ray or an unobserved column never supplies a walkable span.
    """
    a, b = np.asarray(start, float), np.asarray(target, float)
    delta = b-a
    delta[1] = 0.
    run = np.linalg.norm(delta)
    if not .04 <= run <= .251:
        return None
    along = delta/run
    side = np.array([-along[2], 0., along[0]])
    centers = np.linspace(a, a+delta, max(3, ceil(run/(evidence.cell*.45))+1))
    # Require the complete lateral sweep and the destination footprint.
    # Include interior samples. At a voxel edge, sampling just the outer
    # arc can skip an entire column between the end point and the rim.
    radii = np.linspace(0., evidence.radius, 1+max(1, ceil(2*evidence.radius/evidence.cell)))
    ring = np.array([np.cos(t)*along+np.sin(t)*side
                     for t in np.linspace(0, 2*np.pi, 8, endpoint=False)])
    samples = np.vstack([centers] + [strip for r in radii[1:]
                         for strip in (centers+r*side, centers-r*side, centers[-1]+r*ring)])
    keys = set(map(tuple, np.floor(samples[:,[0,2]]/evidence.cell).astype(int)))
    unit = HEIGHT_QUANTUM_M
    height = ceil(evidence.agent_height/unit)
    climb = int(MAX_STEP_M/unit)
    spans = {}
    for key in keys:
        column = sorted(evidence.columns.get(key, ()))
        x,z = (np.asarray(key)+.5)*evidence.cell
        candidates = []
        for y, top in zip(column, column[1:]+[float("inf")]):
            if top-y < height or abs(y*unit-a[1]) > 2*MAX_STEP_M+run+unit:
                continue
            p = [x, y*unit, z]
            if y*unit in evidence.supports(p, p[1]) and not forbidden(p):
                candidates.append((y,top))
        if not candidates:
            return None
        spans[key] = candidates

    origin = evidence.key(a)
    bases = [y for y,_ in spans[origin] if -2*MAX_STEP_M-unit/2 <= y*unit-a[1] <= GROUND_TOLERANCE_M]
    if not bases:
        return None
    first = max(bases)
    links = span_connections(spans, height, climb)
    pending = [(origin, first)]
    surface = {origin: first}
    while pending:
        for key, level in links[pending.pop()]:
            if key not in surface:
                surface[key] = level
                pending.append((key, level))
    if len(surface) != len(keys):
        return None
    # A connected detour inside the footprint cannot bypass a cliff.
    for (x,z), level in surface.items():
        if any(abs(level-surface.get(k,level)) > climb for k in ((x+1,z),(x,z+1))):
            return None
    for point in centers:
        point[1] = surface[evidence.key(point)]*unit
        distance = np.linalg.norm((point-a)[[0,2]])
        if abs(point[1]-first*unit) > MAX_STEP_M+distance+unit/2:
            return None
    if (max(surface.values())-min(surface.values()))*unit <= GROUND_TOLERANCE_M+1e-8:
        # The last step before a riser may still be flat. Only a linked
        # calibration at the actual origin can justify that exception.
        if landing_y is None or abs(landing_y-first*unit) > unit/2:
            return None
    return list(centers)
