#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120
case "${1:-all}" in
    --sam31-only)
        # Meta's gated checkpoint requires an approved HF account/token.
        export HF_HUB_DISABLE_IMPLICIT_TOKEN=0
        "${VLN_SAM31_HF:-.sam31/bin/hf}" download facebook/sam3.1 sam3.1_multiplex.pt --local-dir models
        sha256sum models/sam3.1_multiplex.pt
        exit 0 ;;
    all|--detector-only) ;;
    *) echo "usage: $0 [--detector-only|--sam31-only]" >&2; exit 2 ;;
esac
if [[ "${1:-all}" != --detector-only ]]; then
    "${VLN_HF:-.model/bin/hf}" download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --max-workers 4 --local-dir models/Qwen3.5-0.8B
    "${VLN_HF:-.model/bin/hf}" download sentence-transformers/all-MiniLM-L6-v2 \
    config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt \
    --revision a6ee86b5ffddbfd5bfb2cc7f96f357d8cd094cde --max-workers 4 \
    --local-dir models/all-MiniLM-L6-v2
fi
# Official v8.4.0 assets. Verify content before installing, preserve older PF
# weights for the inactive extended policy and historical comparisons.
download_checked() {
    local path="$1" url="$2" sha="$3"
    if [[ -f "$path" ]] && printf '%s  %s\n' "$sha" "$path" | sha256sum --check --status; then
        return
    fi
    curl -fL --retry 3 --output "$path.partial" "$url"
    printf '%s  %s\n' "$sha" "$path.partial" | sha256sum --check
    mv "$path.partial" "$path"
}
download_checked models/yoloe-26s-seg.pt \
    https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26s-seg.pt \
    48f24206bc8680d60cbbfa296b0140da849669b9515058b72f5a945142df0654
# Ultralytics 8.4.28 resolves the TorchScript text encoder by filename in cwd.
download_checked mobileclip2_b.ts \
    https://github.com/ultralytics/assets/releases/download/v8.4.0/mobileclip2_b.ts \
    35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f

if [[ "${1:-all}" != --detector-only && ! -s models/yoloe-11s-seg-pf.pt ]]; then
    curl -fL --retry 3 --output models/yoloe-11s-seg-pf.pt.partial \
      https://github.com/ultralytics/assets/releases/download/v8.3.0/yoloe-11s-seg-pf.pt
    mv models/yoloe-11s-seg-pf.pt{.partial,}
fi
