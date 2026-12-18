# IP-HME independent spatial knowledge compression (review candidate)

Integrated with main baseline `5721570639f2adf5a74350e0965201b9117316ef`, including compact navigation maps and official training-map manifest partitioning. The new recommended entry point is `cognitive_vln.ip_hme.pretrain`, not the old retrieval-only `train` entry. The original map construction and navigation pipeline is untouched. All work is an experimental implementation, not a proven performance improvement or claim of novelty.

## Hypotheses and mechanism

1. Cache static typed graph features; use the same 3-layer sparse graph encoder, frozen MiniLM, and 8/16/24 global/task/local readers. Add 10-D per-node robot-frame features and verified directed graph distance at query time; no pose-dependent information in the static cache. Position-disabled modes ignore these features. A learned retrieval complement adds up to 64 distinct semantic candidates to the original up-to-128 lexical candidates; it is absent when instruction is disabled. The ranking uses the learned retrieval objective, not oracle labels.
2. Train the actual 48x256 token bottleneck. The set decoder has shared cross-attention, learned output queries, categorical and metric coordinate heads, and a directed region-edge head. No raw node embeddings, node IDs, original graph, instruction or pose enter the set decoder. Hungarian assignment supports unordered instances. Empty slots have an explicit class. Vocabulary comes only from training maps; OOV counts as a miss in exact reconstruction. Overflow is reported, not silently dropped from the denominator. The coordinates are in the native map frame; the reconstruction tolerance is 0.75 m, not a navigation success metric. The region positions can be derived geometric centroids, not necessarily navigable points.
3. Supervise four sets: global retained semantic entities and verified crossing portals; task remaining retained regions when the entire route suffix is supported; local recorded geometry and eligible semantic entities bound within 5m of the current verified graph; snapped final reference position if its suffix is valid. Global/local sets mean recorded facts, not the complete physical world. Local bound entities do not imply visibility. Task regions are a geometric proxy, not proof that every region is named in the instruction. Unknown labels are masked. An optional separate relevance probe uses a *question* (specified object/portal class and XYZ) plus only the compressed tokens to predict verified task relevance; only explicitly reviewed labels are used. This probe is not a test of blind identity/coordinate recovery.
4. Same-map same-instruction paired positions with different known remaining regions: margin loss requires the correct token set to reconstruct its own task labels better than a swapped token set. Pairs closer than 0.25 m are skipped; task labels must differ. Swapped-token evaluation compares exactly the eligible paired subset, not the full dataset. This release does not explicitly train cross-instruction counterfactual pairs or solve repeated-position/loop progress ambiguity.
5. Train a separate full-map reference teacher, then optionally distill matched, correct teacher slot class distributions and coordinates. A teacher must share building split, vocabulary, frozen language backbone and condition mode. Teacher predictions never replace reference targets. Teacher confidence is based on matching ground truth within tolerance; this is training-only. Student evaluation excludes distillation. Teacher is a learned reference, not a mathematical upper bound.

References (motivations, **not** verbatim source-code ports): [PCC, ACL 2025](https://aclanthology.org/2025.acl-long.1394/), [Compress & Cache, NeurIPS 2025](https://proceedings.nips.cc/paper_files/paper/2025/hash/2e01083b381b4865919b4915ef32e3d2-Abstract-Conference.html), [MetaCompress, CVPR 2026](https://github.com/MArSha1147/MetaCompress), [CMC, Findings EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1590/). The source implementations are modality-specific; the present set decoder, graph-distance adaptation, paired supervision and matching are original project-specific code. No external implementation is claimed to have been fully ported or reproduced.

## Data and launch

Install in an independent Python environment (`pip install -r requirements-ip-hme.txt`). Supply existing local `all-MiniLM-L6-v2` weights, the frozen Schema-7 maps, R2R-CE annotation files and references keyed by episode ID with `locations`. Manifest paths are relative to the manifest file. Use mutually exclusive buildings:

```json
{"train":[{"scene":"TRAIN_SCAN_ID","map":"train-map.json"}],"val":[{"scene":"VAL_SCAN_ID","map":"val-map.json"}],"test":[{"scene":"TEST_SCAN_ID","map":"test-map.json"}]}
```

Ordinary validation/test requires independently captured frozen maps. For an initial offline representation study using only official **training** maps, use `--official-proxy-holdout` and partition the official train buildings into train/validation/test; such maps must be flagged `official_training_only: true` and `dataset_split: train`. Supply train annotation/reference files to the separate split flags in that case; samples are filtered by building. This is a train-domain proxy experiment, never official val_unseen evaluation. Do not use privileged val_unseen maps. Use true captured-map validation later.

```bash
COMMON=(--manifest manifest.json --train-annotation train.json.gz --train-reference train_gt.json.gz \
        --val-annotation val.json.gz --val-reference val_gt.json.gz \
        --weights models/all-MiniLM-L6-v2 --device cuda)
CFG=configs/ip_hme/D_compression.json
python -m cognitive_vln.ip_hme.pretrain "${COMMON[@]}" --config "$CFG" --baseline full --output artifacts/ip-hme-teacher
python -m cognitive_vln.ip_hme.pretrain "${COMMON[@]}" --config "$CFG" --output artifacts/ip-hme-student \
  --teacher artifacts/ip-hme-teacher/best.pt
python -m cognitive_vln.ip_hme.pretrain "${COMMON[@]}" --config "$CFG" --output artifacts/ip-hme-probe \
  --probe artifacts/ip-hme-student/best.pt
```

No test set is needed for development. Once selection is frozen, optionally specify both `--test-annotation` and `--test-reference`; evaluate only on the best validation checkpoint. Use distinct output directories. `--train-labels`, `--val-labels`, `--test-labels` use prior documented per-pose reviewed label JSON format. The explicit review probe sees class and position as its question and uses no hidden original-node representation. Without these labels its metrics are null, not zero.

## Controlled experiments

- A–F configurations: `A_compression.json` through `F_compression.json`. Train independently on identical splits. `D_compression_no_counterfactual.json`, `D_compression_no_relative.json`, `D_compression_lexical_only.json` isolate new additions. Distillation is a separate `--teacher` switch; compare with and without. `D_compression_{32,64,96,128}.json` are budget sweeps. Repeat 3–5 seeds (modify `seed` in copies of config), report building-level variability.
- Fixed decoder capacity and vocabulary across compared groups. `--baseline ip_hme` vs `topk` (learned full-node retrieval), `pool` (uniform ordered chunks), `random` (fixed-seed uniform sample), `null` (zeros), `full` (all encoded nodes, uncompressed learned reference). All except null condition the representation on the allowed instruction and pose. Controls are trained with the same decoder; full teacher separate. Top-K is not a MiniLM lexical baseline. `--probe` freezes the entire encoder and creates a freshly initialized decoder; not a held-out transfer task by itself.
- F1 is one-to-one exact category and Euclidean distance <= 0.75m. Report all targets, predicted slots, OOV, overflow, coordinate MAE on forced matches, observed topology F1 with oracle-matched slots and stricter end-to-end topology F1 including missed nodes and spurious edges. No graph edge prediction is accepted as a physical safety guarantee. `matched` vs `swapped` are exactly the paired-subset intervention. Report task/goal metrics separately. Decoder has finite output slots (256 global, 32 task, 128 local, 1 goal); overflow can cap recall. These budgets are experimental, not validated choices.
- Null/control probes are essential: even a strong decoder can learn common map priors. A high reconstruction score does not prove navigation success. Need real scene-held-out tests, A–F comparisons, controlled frozen probe results, complete latency/memory measures, and ultimately fixed-policy navigation to establish the original H1–H5 hypotheses. Do not call current implementation a SOTA solution.

## Training performance and validation

The sampler indexes traversable positions with a KD-tree, resolves ties by
distance and node index, and stops segment searches only when Dijkstra has
finalized the requested cost. Pose features still use all reachable nodes.
The frozen language backbone caches node embeddings in host memory. Map
targets and directed neighborhoods are reusable across epochs. Task labels,
instruction candidates and supported goals remain specific to each example.

The loss batches the cost transfer as in the
[DETR matcher](https://github.com/facebookresearch/detr/blob/main/models/matcher.py).
Each example uses its own rectangular matrix, excluding padding. Up to four
CPU threads solve large independent assignments. Counterfactual pairs reuse
repeated assignments while retaining the original pair weights. Large sparse
attention layers process independent heads in blocks and use
[PyTorch activation checkpointing](https://docs.pytorch.org/docs/stable/checkpoint.html)
on deterministic attention only. Dropout remains outside recomputation.
Normalization still covers every incoming edge. The model uses FP32.

A short comparison against revision `2807a7d` used a shared A100, frozen
MiniLM, seed 173, the 250-class training vocabulary, the joint 256-dimensional
model and batch limit 16. Times are medians of three passes after one warmup,
including forward, backward, clipping and AdamW updates. Memory is the peak
PyTorch allocation. GPU sharing affects timings.

| Training workload | Earlier time | Updated time | Earlier peak | Updated peak |
| --- | ---: | ---: | ---: | ---: |
| 74 poses, eight route batches on four maps | 14.46 s | 4.09 s | 11.34 GiB | 4.83 GiB |
| 16 poses on vyrNrziPKCB, episode 10367 | 5.52 s | 1.53 s | 18.03 GiB | 7.55 GiB |

The four maps were GdvgFV5R1Z5, mJXqzFtmKg4, ur6pFq6Qu1A and vyrNrziPKCB.
The 74 poses had identical input features and targets in both versions.
With identical fixed decoder predictions on CPU, maximum absolute differences
were below 1e-6 for loss and 3e-9 for gradients with respect to predictions.
Floating-point reductions can change later training trajectories. These
measurements establish neither full-epoch throughput nor validation quality.

Run `python -m pytest -q tests/test_ip_hme*.py tests/test_official_training_map.py`
in the training environment. Earlier synthetic reports cover toy examples
only. The independent pretraining entry saves best and last epoch weights
without optimizer resume. Object and portal relevance still require reviewed labels.

## Current map contract and first official-map experiment

The compact navigation export removes review status and raw views. Retained objects and regions are map facts, not visual ground truth. The adapter preserves region groups, rejects traversal through explicitly vetoed nodes, and never reconstructs deleted observations. Official conversion maps remain privileged train-only data; held-out training buildings are an offline proxy, not official navigation validation.

```bash
# Simulation environment
python -m cognitive_vln.semantic.official_training_map \
  --scene-root data/scene_datasets --sample-scenes 13 --seed 173 \
  --train-annotation data/r2r/R2R_VLNCE_v1-3/train/train.json.gz \
  --output artifacts/official-training-maps
# IP-HME training environment
python -m cognitive_vln.ip_hme.prepare_manifest \
  --conversion artifacts/official-training-maps/manifest.json \
  --output artifacts/ip-hme-split.json --train-scenes 10 --val-scenes 3 --seed 173
python -m cognitive_vln.ip_hme.pretrain \
  --config configs/ip_hme/D_compression.json --manifest artifacts/ip-hme-split.json \
  --train-annotation data/r2r/R2R_VLNCE_v1-3/train/train.json.gz \
  --train-reference data/r2r/R2R_VLNCE_v1-3_preprocessed/train/train_gt.json.gz \
  --val-annotation data/r2r/R2R_VLNCE_v1-3/train/train.json.gz \
  --val-reference data/r2r/R2R_VLNCE_v1-3_preprocessed/train/train_gt.json.gz --official-proxy-holdout \
  --weights models/all-MiniLM-L6-v2 --device cuda --output artifacts/ip-hme-first
```

The sampled manifest splits whole buildings across area bands. The start pose already present in official reference locations is counted once. Terminal poses are excluded except for single-location routes. The report includes supported samples per scene. Use genuine official training annotations/references, and fresh output directories. `stride` is reference-record stride, not a metric sampling interval. Slot overflow and unsupported suffixes are audited. Training is not a closed-loop navigation result.

### Navigation-only input contract (feature version 3)

The graph now uses five node types and eight typed relations. Historical views, observation counts, confidence, review flags, visual confirmation flags and unverified geometry edges are not encoder inputs. Scalar features are 16 navigation values plus 16 validity flags (32 total): XYZ, clearance, area, approach/object range, region membership count, binding count, traversable degree, floor availability, XYZ extent and traversal/stop safety flags. Explicitly rejected objects are excluded at the export boundary; all retained objects and regions are map annotations independent of historical review metadata. Verified portal crossing and geometry edges remain physical topology constraints, not semantic-review signals. Independent task-relevance labels are still optional training-only supervision, never encoder features. Old weights must be retrained; cache feature version changes automatically. The 48-token readers and decoder architecture remain unchanged. Historical benchmark/parameter reports do not measure this revision.

### Larger training splits and early stopping

For an expanded training set, keep the same held-out training buildings when
comparing against the earlier proxy experiment. Resolve every map from the new
train conversion manifest. Official unseen validation and test maps stay excluded.
The sampler shares read-only pose features across repeated instructions within
one split, with exact building, position and heading keys. Each instruction keeps
its own lexical candidates and each episode keeps its own route labels.

Set `early_stopping_patience` in the pretraining JSON to a positive integer
to stop after that many consecutive validation epochs without a strictly lower
`decode_loss`. An improvement resets the count. This adapts the patience rule
of Transformers EarlyStoppingCallback to the project training loop. Without
the setting, training runs for the configured epoch count. The report records
`best_epoch` and `early_stopped`. Use `best.pt` for model selection and
`last.pt` for the final completed epoch.

On shared GPUs, pass e.g. `--cuda-budget-mib 12288` to pretraining. After CPU
sample preparation, the worker waits for enough capacity before model placement
and checks again before each batch. It counts device free memory plus memory
reserved by its own PyTorch allocator. While waiting it releases unused cached
blocks and retries every 30 seconds. This check cannot reserve the GPU against
concurrent allocations. It leaves the precision, data order and batch size unchanged.


The training log reports sample preparation time for each split. At the
first batch and every 100 batches, it reports cumulative examples per second
since the start of the epoch (including capacity waits), plus peak allocated
and reserved CUDA memory in MiB for that training epoch.
