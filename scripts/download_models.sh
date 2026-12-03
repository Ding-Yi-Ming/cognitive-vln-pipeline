#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120
"${VLN_HF:-.model/bin/hf}" download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --max-workers 4 --local-dir models/Qwen3.5-0.8B
"${VLN_HF:-.model/bin/hf}" download sentence-transformers/all-MiniLM-L6-v2 \
    config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt \
    --revision a6ee86b5ffddbfd5bfb2cc7f96f357d8cd094cde --max-workers 4 \
    --local-dir models/all-MiniLM-L6-v2
if [[ ! -s models/yoloe-11s-seg-pf.pt ]]; then
    curl -fL --retry 3 --output models/yoloe-11s-seg-pf.pt.partial \
      https://github.com/ultralytics/assets/releases/download/v8.3.0/yoloe-11s-seg-pf.pt
    mv models/yoloe-11s-seg-pf.pt{.partial,}
fi
