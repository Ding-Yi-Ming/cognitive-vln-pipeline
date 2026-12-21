"""Training-only visual spot checks against a horizontal section of the map."""

import pickle

import numpy as np

from .config import config, directory, parser, read


def plot(c):
    from matplotlib import pyplot as plt

    root = directory(c)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, scene in zip(
        axes.flat,
        sorted(s for s, g in read(root / "jobs.json").items() if "train" in g)[:4],
    ):
        with (root / f"train-{scene}.pkl").open("rb") as f:
            eps = pickle.load(f)
        with np.load(root / (scene + ".npz")) as d:
            xyz = d["xyz"]
            edge = d["edge"].T
        eid, _, trace = next(
            row for row in eps if row[-1]["samples"][0]["label"]["covered"]
        )
        points = np.array([x["position"] for x in trace["states"]])
        h = points[0, 1]
        lines = xyz[edge]
        for a, b in lines[(abs(lines[:, :, 1] - h) < 0.45).all(1)]:
            ax.plot([a[0], b[0]], [a[2], b[2]], color="#d9e2ed", lw=0.45, zorder=0)
        ax.plot(
            points[:, 0], points[:, 2], color="#153e63", lw=2, label="Habitat replay"
        )
        ax.scatter(*points[0, [0, 2]], color="#009876", s=58, zorder=4, label="Start")
        ax.scatter(
            *points[-1, [0, 2]],
            color="#ec5138",
            s=60,
            zorder=4,
            marker="X",
            label="Expert STOP",
        )
        for x in trace["samples"][::4]:
            positive = [x["rows"][i] for i in x["label"]["positive"]]
            for i in positive:
                ax.scatter(
                    xyz[i, 0], xyz[i, 2], facecolors="none", edgecolors="#bd7500", s=34
                )
        ax.set_title(
            f"{scene}   /   train {eid}   /   height {points[:, 1].min():.1f} to {points[:, 1].max():.1f} m"
        )
        ax.set_xlim(points[:, 0].min() - 1.8, points[:, 0].max() + 1.8)
        ax.set_ylim(points[:, 2].max() + 1.8, points[:, 2].min() - 1.8)
        ax.set_aspect("equal")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Replay and accepted waypoints (gold)   ·   XZ projection in metres")
    fig.savefig(root / "replay.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    plot(config(parser().parse_args().config))
