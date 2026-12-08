#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .bootstrap artifacts/logs
install_qwen_accel() {
  if [[ ! -x .model/bin/python ]]; then
    echo "First run bash scripts/setup_env.sh model" >&2
    exit 1
  fi
  .model/bin/python - <<'CHECK_STACK'
import torch
import transformers
if torch.__version__.split("+")[0] != "2.8.0" or torch.version.cuda != "12.8" or transformers.__version__ != "5.3.0":
    raise SystemExit("Qwen acceleration expects torch 2.8.0/cu128 and transformers 5.3.0; restore the project model environment first.")
CHECK_STACK
  .model/bin/python -m pip install setuptools wheel packaging psutil ninja einops
  # CUDA extensions must build against the existing torch/cu128 ABI, not a
  # different torch inside pip's isolated build environment.
  MAX_JOBS="${MAX_JOBS:-4}" .model/bin/python -m pip install --no-build-isolation -r requirements-qwen-accel.txt
  .model/bin/python -m pip check
  .model/bin/python -m pip freeze > artifacts/logs/model-pip-freeze.txt
}
case "${1:?usage: setup_env.sh sim|sim-bullet|model|qwen-accel|sam31|boxer}" in
  sim|sim-bullet)
    if [[ ! -x .bootstrap/bin/micromamba ]]; then
      curl -fsSL --retry 3 https://micro.mamba.pm/api/micromamba/linux-64/2.5.0 |
        tar -xj -C .bootstrap bin/micromamba
    fi
    export MAMBA_ROOT_PREFIX="$PWD/.bootstrap/mamba"
    sim_build='habitat-sim=0.3.3=py3.9_headless_linux_*'
    if [[ "$1" == sim-bullet ]]; then
      sim_build='habitat-sim=0.3.3=py3.9_headless_bullet_linux_*'
    fi
    sim_prefix="$PWD/.$1"
    if [[ ! -x "$sim_prefix/bin/python" ]]; then
      .bootstrap/bin/micromamba create -y -p "$sim_prefix" -c conda-forge -c aihabitat \
          python=3.9 pip numpy=1.26.4 "$sim_build"
    fi
    "$sim_prefix/bin/python" -m pip install -r requirements-sim.txt
    .bootstrap/bin/micromamba list -p "$sim_prefix" --explicit > "artifacts/logs/$1-conda-lock.txt"
    "$sim_prefix/bin/python" -m pip freeze > "artifacts/logs/$1-pip-freeze.txt"
    ;;
  model)
    python3 -m venv .model
    .model/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0
    .model/bin/python -m pip install -r requirements-model.txt
    install_qwen_accel
    ;;
  qwen-accel)
    install_qwen_accel
    ;;
  sam31)
    python3 -m venv .sam31
    .sam31/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0
    .sam31/bin/python -m pip install -r requirements-sam31.txt
    .sam31/bin/python -m pip freeze > artifacts/logs/sam31-pip-freeze.txt
    ;;
  boxer)
    boxer_root="${VLN_BOXER_ROOT:-../boxer}"
    revision=3fd6a70594a923dbf72d6b7585a0c05ac34b7019
    if [[ ! -d "$boxer_root/.git" ]]; then
      git clone https://github.com/facebookresearch/boxer.git "$boxer_root"
      git -C "$boxer_root" checkout --detach "$revision"
    fi
    if [[ "$(git -C "$boxer_root" rev-parse HEAD)" != "$revision" ||
          -n "$(git -C "$boxer_root" status --porcelain --untracked-files=no)" ]]; then
      echo "Boxer must be an unmodified official checkout at $revision" >&2
      exit 1
    fi
    python3.12 -m venv .boxer
    .boxer/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
    .boxer/bin/python -m pip install 'numpy<2' scipy pillow 'opencv-python-headless<4.12' tqdm dill
    .boxer/bin/python -m pip check
    .boxer/bin/python -m pip freeze > artifacts/logs/boxer-pip-freeze.txt
    ;;
  *) exit 2 ;;
esac
