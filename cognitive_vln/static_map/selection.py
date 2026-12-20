import math


def best(history):
    if not history or any(
        not math.isfinite(r["validation"]["clean_loss"]) for r in history
    ):
        raise ValueError("invalid validation loss")
    return min(history, key=lambda r: (r["validation"]["clean_loss"], r["epoch"]))[
        "epoch"
    ]
