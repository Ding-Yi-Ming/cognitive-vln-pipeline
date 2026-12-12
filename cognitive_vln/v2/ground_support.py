"""Calibrate a depth surface against a continuously walked landing.

The step filter is a NumPy/SciPy port of Martin Wermelinger's StepFilter.cpp
(ETH Zurich ASL, traversability_estimation 14d24c059e1c). BSD-3-Clause,
Copyright (c) 2015 Peter Fankhauser. See pipeline/upstream_licenses/
ETH-traversability.txt. Walk anchors and column selection are VLN adapters.
"""
from collections import defaultdict

import numpy as np
from scipy import ndimage

from .elevation import GROUND_RETURN_TOLERANCE_M, HEIGHT_QUANTUM_M


def step_filter(height, cell, *, critical=.12, first_radius=.04,
                second_radius=.04, critical_cells=4):
    """Two circular passes over valid elevations, NaN for no local evidence."""
    if cell <= 0 or critical <= 0 or critical_cells <= 0 or min(first_radius, second_radius) < 0:
        raise ValueError("invalid step filter configuration")

    def disk(radius):
        n = int(np.ceil(radius/cell))
        x, z = np.ogrid[-n:n+1, -n:n+1]
        return (x*x+z*z)*cell**2 <= radius**2+1e-12

    valid = np.isfinite(height)
    first = disk(first_radius)
    hi = ndimage.maximum_filter(np.where(valid, height, -np.inf),
                                footprint=first, mode="constant", cval=-np.inf)
    lo = ndimage.minimum_filter(np.where(valid, height, np.inf),
                                footprint=first, mode="constant", cval=np.inf)
    steps = np.where(valid, hi-lo, -np.inf)
    second = disk(second_radius)
    peak = ndimage.maximum_filter(steps, footprint=second, mode="constant", cval=-np.inf)
    count = ndimage.convolve((steps > critical).astype(np.int32), second, mode="constant")
    known = np.isfinite(peak)
    step = np.where(known, peak, 0.) * np.minimum(1., count/critical_cells)
    return np.where(known, np.maximum(0., 1.-step/critical), np.nan)


def landing_support(row, elevation, origin, shape, veto):
    """Find flat, positively observed support under biased foot poses.

    Require a chain of actual motion on the same measured plane. Never
    extrapolate an offset to an unobserved cell or a different tread.
    Returns world XZ keys mapped to (sensor Y, navigation Y).
    """
    if len(row["walk_links"]) < 2:
        return {}
    unit = HEIGHT_QUANTUM_M
    # This bound applies only beneath walked centres. A new step still has
    # to satisfy the normal climb limit relative to the measured surface.
    def surface(key, foot):
        return max((h for h in elevation.columns.get(key, ())
                    if foot-.30 <= h*unit <= foot+elevation.agent_height), default=None)

    anchors = {}
    for key, (_, point) in row["walk_points"].items():
        y = point[1]
        h = surface(key, y)
        if h is not None and y-h*unit > GROUND_RETURN_TOLERANCE_M:
            anchors[key] = h
    if len(anchors) < 3:
        return {}
    links = defaultdict(set)
    for a, b in row["walk_links"]:
        if a in anchors and b in anchors and abs(anchors[a]-anchors[b]) <= 1:
            links[a].add(b)
            links[b].add(a)
    seeds = sorted(k for k in links if len(links[k]) >= 2)
    if not seeds:
        return {}

    # Limit the filter to rays and returns actually observed from this band.
    # Reject body-height returns and avoid conflating vertically stacked rooms.
    measured = np.full(shape, np.nan)
    x0, z0 = origin
    low, high = min(anchors.values())-1, max(anchors.values())+1
    for x, z in row["ray"].keys() | row["drop"].keys() | row["floor"].keys() | row["walk"]:
        heights = elevation.columns.get((x, z), ())
        h = max((v for v in heights if low <= v <= high), default=None)
        if h is None or any(h < v <= h+elevation.agent_height/unit for v in heights):
            continue
        measured[x-x0, z-z0] = h*unit
    # An ETH filter window must reach at least the next sample on our grid.
    score = step_filter(measured, elevation.cell, first_radius=elevation.cell,
                        second_radius=elevation.cell)
    good = np.isfinite(measured) & (score > 0) & ~veto
    # Each accepted patch needs positive support in both horizontal axes.
    def neighbors(axis):
        return ndimage.convolve1d(good.astype(np.uint8), [1, 0, 1], axis=axis,
                                  mode="constant") > 0
    good &= neighbors(0) & neighbors(1)
    result = {}
    for h in sorted({anchors[k] for k in seeds}):
        mask = good & (np.abs(measured-h*unit) <= unit+1e-8)
        components, _ = ndimage.label(mask)
        offsets = defaultdict(list)
        for k in seeds:
            if anchors[k] != h:
                continue
            component = components[k[0]-x0, k[1]-z0]
            if not component:
                continue
            linked = [n for n in links[k] if components[n[0]-x0, n[1]-z0] == component]
            if len(linked) >= 2:
                for x, z in [k, *linked]:
                    offsets[component].append(row["walk_points"][x,z][1][1]-measured[x-x0,z-z0])
        for component, samples in offsets.items():
            bias = float(np.median(samples))
            for i, j in np.argwhere(components == component):
                key = (i+x0, j+z0)
                # A new view from a lower tread may label part of this
                # same patch as ordinary ground. Keep one navigation datum
                # across the patch so that observation cannot split it.
                y = float(measured[i,j])
                result[key] = (y, y+bias)
    return result
