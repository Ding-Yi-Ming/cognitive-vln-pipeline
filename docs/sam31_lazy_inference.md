# SAM 3.1 lazy mask generation and parallel fixed-vocabulary inference

Primary references:
- DART, https://github.com/mkturkcan/DART/blob/main/sam3/model/sam3_multiclass_fast.py
  (batched grounding, cached text, lazy masks).
- Ultralytics v8.4.226, https://github.com/ultralytics/ultralytics/blob/v8.4.226/ultralytics/models/sam/predict.py
  and sam3/sam3_image.py, sam3/maskformer_segmentation.py.

Production uses the same pinned checkpoint and official grounding/segmentation
head. The original confidence expression and class-wise box NMS run before the
mask head; every text prompt is evaluated. Only surviving classes and queries
enter the mask head. Padded queries are removed in original NMS order. No
additional presence cutoff, class pruning, quantization, reduced resolution,
or change to downstream polygon deduplication. Fixed prompt embeddings are
cached per ordered prompt batch for the lifetime of a model worker. The
official single-image preprocessing is reused without repeating the high-level
prediction wrapper. Masks and boxes transfer to CPU once.

Prompt batch size is 16 (upstream default max_text_batch). Mapping config
sam31_workers=2 allows two independent resident worker processes on the same
GPU for the fixed offline stage. Set to 1 or 4 for throughput comparisons.
This precomputes only selected rendered image cache entries, then the existing
ordered CPU admission/fallback logic consumes them. Prefetch is not a fully
streamed CPU/GPU pipeline; cache IO and a separate admission pass remain.
Memory capacity does not guarantee higher throughput. The boundary detector
continues to use a single model. The new inference metadata deliberately
invalidates old SAM caches; existing experiment results stay untouched.

No GPU equivalence or speed claim before testing. FP16 batch shapes and
kernel selection can cause numeric changes; use the previous Git commit as
the reference, compare proposal labels/scores/polygon IoU and final 3D
recall. The DART TensorRT detection-only backend is not adopted.

## Server benchmark

Use an independent GPU allocation (do not contend with the active recall
experiment). All runs use the same 24 exact image bytes and full 240
prompts. No prediction cache. Old Git worktree is the baseline; do not run
an old code path inside the new production worker.

```bash
git worktree add --detach /tmp/vln-sam31-before 74b2c834d0a4013450a0620e0fca909bed8ebfb6
ROOT="$PWD"
SCRIPT="$ROOT/scripts/benchmark_sam31.py"
# IMAGES must be a previous geometry/detector_rgb directory.
IMAGES="$(realpath "$IMAGES")"
# cwd must also be the old worktree: the worker uses python -m.
(cd /tmp/vln-sam31-before && PYTHONPATH=/tmp/vln-sam31-before "$ROOT/.sim/bin/python" "$SCRIPT" --python "$ROOT/.sam31/bin/python" --weights "$ROOT/models/sam3.1_multiplex.pt" --images "$IMAGES" --workers 1 --batch 8 --output "$ROOT/artifacts/sam31-before.json")
for SPEC in 1:8 1:16 1:32 2:16 4:16; do
  W=${SPEC%:*}; B=${SPEC#*:}
  PYTHONPATH="$ROOT" .sim/bin/python "$SCRIPT" --images "$IMAGES" --workers "$W" --batch "$B" --baseline artifacts/sam31-before.json --output "artifacts/sam31-${W}w-${B}b.json"
done
```

32 prompts is an explicit experimental override of upstream's limit, not
the production default. It may exceed free VRAM. Two workers are the default
offline experiment; set mapping.sam31_workers=1 if memory or throughput
regresses. Startup, warmup, wall throughput, per-image latency, worker
memory peaks and candidate polygon regression are separately recorded.

Local verification: the two tensor-level tests (selection/NMS, sparse
query order and context with an independent toy mask head) passed on CPU
PyTorch/torchvision with a stub for the Ultralytics coordinate conversion.
This environment has no installed pinned Ultralytics or CUDA checkpoint;
the actual integration tests in tests/test_sam31_lazy.py and end-to-end
regression must run in the server SAM environment. Do not infer GPU speed
or bitwise equivalence from the toy test.
