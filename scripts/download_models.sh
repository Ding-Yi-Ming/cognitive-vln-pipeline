#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120
download_sam31() {
    # Meta's gated checkpoint requires an approved HF account/token.
    HF_HUB_DISABLE_IMPLICIT_TOKEN=0 "${VLN_SAM31_HF:-.sam31/bin/hf}" download facebook/sam3.1 sam3.1_multiplex.pt --local-dir models
    sha256sum models/sam3.1_multiplex.pt
}

case "${1:-all}" in
    --sam31-only|--detector-only)
        download_sam31
        exit 0 ;;
    --ranker-only)
        "${VLN_HF:-.model/bin/hf}" download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --max-workers 4 --local-dir models/Qwen3.5-0.8B
        exit 0 ;;
    --label-models|--label-27b|--label-9b)
        models=(Qwen3.8-27B Qwen3.5-9B)
        [[ "$1" != --label-27b ]] || models=(Qwen3.8-27B)
        [[ "$1" != --label-9b ]] || models=(Qwen3.5-9B)
        for model in "${models[@]}"; do
            "${VLN_HF:-.model/bin/hf}" download "Qwen/$model" --local-dir "models/$model" --max-workers 4
        done
        exit 0 ;;
    all) ;;
    *) echo "usage: $0 [--sam31-only|--ranker-only|--label-models|--label-27b|--label-9b]" >&2; exit 2 ;;
esac
"${VLN_HF:-.model/bin/hf}" download sentence-transformers/all-MiniLM-L6-v2 \
config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt \
--revision a6ee86b5ffddbfd5bfb2cc7f96f357d8cd094cde --max-workers 4 \
--local-dir models/all-MiniLM-L6-v2
download_sam31

