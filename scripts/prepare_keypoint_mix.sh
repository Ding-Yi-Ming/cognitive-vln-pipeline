#!/usr/bin/env bash
# Run as a monitored tmux job from the repository root. Use a fresh folder.
set -euo pipefail
umask 077
root="$PWD"
v=$(realpath -m "${1:?provide a new data directory}")
mkdir "$v"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MKL_THREADING_LAYER=SEQUENTIAL PYTHONPATH="$root:$root/scripts:$root/artifacts/static-map-20261218/deps"
# This host pairs the pinned NeoBERT SwiGLU layer with flash-attn 2.8.3.
export XFORMERS_IGNORE_FLASH_VERSION_CHECK=1
a="$root/data/scalevln/og/r2r_preprocess_data.zip"
m="$root/data/scalevln/scene_datasets/hm3d/train"
rev=9b74d5aa58e371c9bc16b2ccb64748cddf9bf1c6
git init -q "$v/official"
git -C "$v/official" fetch --depth 1 https://github.com/matterport/habitat-matterport-3dresearch.git "$rev"
git -C "$v/official" checkout --detach "$rev"
.sim/bin/python - "$v" "$m" "$a" <<'PY'
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from prepare_hm3dsem_geometry import official
from prepare_scalevln_topology import prepare

v, meshes, archive = map(Path, sys.argv[1:])
cfg = json.loads(Path("runs/map_point_policy_c8_j2/data/config.json").read_text())
(v / "config.json").write_text(json.dumps(dict(cfg, run=str(v)), indent=2))
with ZipFile(archive) as raw:
    names = set(raw.namelist())
jobs = {}
for scene in sorted(official(v / "official")):
    file = meshes / scene / (scene[6:] + ".basis.navmesh")
    if file.exists() and "r2r_preprocess_data/connectivity/" + scene + "_connectivity.json" in names:
        jobs[scene] = file, v / "graphs" / (scene + ".npz")
with ProcessPoolExecutor(5) as pool:
    stats = dict(zip(jobs, pool.map(prepare, jobs.values())))
if not stats or any("rejected" in s for s in stats.values()):
    raise ValueError("Missing semantic training mesh")
(v / "graphs/manifest.json").write_text(json.dumps(dict(scenes=stats)))
PY
.sim/bin/python scripts/prepare_hm3dsem_geometry.py --source data/hm3dsem/zhuhu00 \
  --official "$v/official" --graphs "$v/graphs" --out "$v/boxes.json"
.sim/bin/python scripts/index_scale_routes.py --config "$v/config.json" --out "$v/source" \
  --archive "$a" --labels "$v/official" --boxes "$v/boxes.json" --meshes "$m"
.sim/bin/python scripts/replay_scale_routes.py "$v/config.json" --workers 5
.sim/bin/python scripts/keypoint_scale_graphs.py "$v" "$a" "$m"
for stage in vocabulary prepare geometry; do
  .model/bin/python scripts/build_scale_memory.py "$v/config.json" "$stage"
done
.sim/bin/python scripts/rxr_fit_pool.py audit "$v/english-pool"
.sim/bin/python scripts/prepare_keypoint_references.py
.sim/bin/python scripts/keypoint_english_stops.py runs/map_point_policy_c8_j2/data/config.json \
  "$v/english-pool/english.json" "$v/stops.json"
.model/bin/python scripts/keypoint_augment.py generate "$v"
.model/bin/python scripts/keypoint_augment.py encode "$v"
