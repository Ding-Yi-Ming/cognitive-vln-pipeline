"""Current RGB evidence for online navigation decisions."""
from pathlib import Path
from PIL import Image
import numpy as np


def save_current(live, directory, index):
    view = "front" if "front" in live.last_views else next(iter(live.last_views), None)
    if view is None:
        return None
    path=Path(directory)/f"{index:04d}_current.png"
    path.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(np.asarray(live.last_views[view]["rgb"])[...,:3].astype(np.uint8)).convert("RGB").save(path)
    return str(path.resolve())


def decision_visual(current):
    """Use only the current observation; never load archived map images."""
    if not current:
        return None,[]
    return current,[{"panel":1,"source":"current_rgb"}]
