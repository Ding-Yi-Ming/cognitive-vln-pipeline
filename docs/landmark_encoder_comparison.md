# Comparing text encoders on a frozen navigation map

Use the same map, navigation configuration, episode manifest and controller options for both runs. Exclude every paraphrase of each mapping trajectory. The command below uses the merged Jina v5 Nano text-matching export. It runs on CPU in the existing model environment and requires no model training. Check the [model card and license](https://huggingface.co/jinaai/jina-embeddings-v5-text-nano-text-matching) before use.

```bash
ENCODER=models/jina-embeddings-v5-text-nano-text-matching
hf download jinaai/jina-embeddings-v5-text-nano-text-matching \
  --revision a75863a1a1ada69eda80f20ae26b5f40b4a823bc \
  --include '*.json' --include model.safetensors --include README.md \
  --local-dir "$ENCODER"

# MANIFEST, CONFIG, MAP and OUT refer to one scene. Use a fresh OUT directory.
mapfile -t IDS < <(.sim/bin/python - "$MANIFEST" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    split = json.load(f)
excluded = set(map(str, split['mapping_overlap_episode_ids']))
print(*sorted(set(map(str, split['full_episode_ids'])) - excluded, key=int), sep='\n')
PY
)
.sim/bin/python -m cognitive_vln.v3.evaluate_landmark_routes \
  --map "$MAP" --config "$CONFIG" --output "$OUT" \
  --encoder-weights "$ENCODER" --contrast-stops --adaptive-execution \
  --episode-ids "${IDS[@]}"
```

The override applies to this invocation. The default remains the checkpoint in the configuration. Both short landmark phrases and map descriptions use the same default document prompt. The merged model uses the last unmasked token and L2 normalization. The local loader uses Transformers' native EuroBERT implementation, with remote code disabled. Check the actual parameter count, prompt and pooling in run.json. This export loads 211,766,016 parameters.

Report success and SPL at the episode level, changes on matched episode IDs and consistency across paraphrases of the same route. Treat these as known-map results. Text embedding timing excludes initial map indexing and motion control. CPU contention affects timing under concurrent evaluation.
