import json
from pathlib import Path

import torch


def dump(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    temp.replace(path)


def save(path, value):
    temp = path.with_suffix(".pt.tmp")
    torch.save(value, temp)
    temp.replace(path)


def load(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True)


def file_info(path):
    stat = Path(path).stat()
    return dict(
        path=str(Path(path).resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns
    )


def read(path):
    return json.loads(path.read_text())
