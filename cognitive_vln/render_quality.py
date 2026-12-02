import numpy as np


def background_fraction(observation):
    rgb, depth = observation["rgb"], observation["depth"]
    # The RGB and depth cameras have the same pose and field of view.
    rows = ((np.arange(rgb.shape[0]) + .5) * depth.shape[0] / rgb.shape[0]).astype(int)
    cols = ((np.arange(rgb.shape[1]) + .5) * depth.shape[1] / rgb.shape[1]).astype(int)
    aligned = depth[np.ix_(rows, cols)]
    background = (rgb.max(axis=-1) <= 2) & (~np.isfinite(aligned) | (aligned <= 0))
    return float(background.mean())
