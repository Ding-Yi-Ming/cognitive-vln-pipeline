#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .bootstrap artifacts/logs
case "${1:?usage: setup_env.sh sim|sim-bullet|model|sam31}" in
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
    .model/bin/python -m pip freeze > artifacts/logs/model-pip-freeze.txt
    ;;
  sam31)
    python3 -m venv .sam31
    .sam31/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0
    .sam31/bin/python -m pip install -r requirements-sam31.txt
    .sam31/bin/python -m pip freeze > artifacts/logs/sam31-pip-freeze.txt
    ;;
  *) exit 2 ;;
esac
