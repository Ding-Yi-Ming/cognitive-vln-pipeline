# Class-agnostic SAM 3.1 + offline VLM annotation

## Contract

- The same SAM 3.1 checkpoint uses **SAM3Predictor** visual point-grid mask generation
  in automatic mode, without category prompts. Text mode remains a baseline.
- Use only actual acquired mapping observations and existing near-range RGB-D
  support. Unnamed masks cannot merge via name equality or the ordinary 40 cm
  shortcut. Use measured surface overlap and the co-visible distinct-object veto.
- Freeze fused instances, per-instance full/crop visual evidence (up to three
  views with selection based on depth quality and view diversity), and image
  SHA256s. The artifact never contains a predicted semantic label.
- `instance-label` local worker loads exactly one model in BF16. Default is
  `Qwen3.8-27B`; `Qwen3.5-9B` uses the same interface. Both use the Qwen3.5
  model architecture and multi-image processor. No navigation ranker changes.
- Annotation output is validated against supplied IDs and views. A complete
  first pass covers every renderable instance, with one retry for invalid
  responses. A clear rejection or uncertainty is not a failed request.
  Unknown/invalid/missing evidence stays in the frozen instance/audit and
  cannot become an active landmark. All-invalid output fails closed.
- A recognized category is mapped to the existing atomic semantic vocabulary
  where possible, with open-vocabulary object nouns allowed. SAM confidence
  remains mask quality, not VLM classification probability. Inherited labels
  on observations exist for downstream compatibility, not separate per-view
  classifications. Model/weight identity and actual references are retained.
- Ordinary instance, region boundary, object ownership and structural portal
  GPT spatial review, and graph connectivity/approach checks remain. The
  legacy `object_label_source=sam31_fixed` is the existing detector-owned
  layer admission contract, not the semantic model name; see
  `object_prompt_policy=automatic_instance_masks` and `instance_labeling`
  for actual label provenance. Existing core landmark tiers still decide
  navigation importance. No held-out instruction or official annotation used.

## Interface

`configs/main.json`: `mapping.sam31_mode` is automatic/text; `instance_labeling`
contains model, local Python, model root, batch size, views, crop/context sizes,
maximum generated tokens, timeout. SAM and rendering resources close before
the local label model loads, and the label model exits before GPT spatial review.

`map` and `rebuild-map` accept `--sam31-mode`, `--label-model`.
`replay-objects --freeze-only` exports the frozen input, and
`replay-objects --frozen-instances PATH --label-model MODEL` skips all SAM
inference and geometry fusion, validates capture identity and image hashes,
and creates a fresh object layer from the selected model. The prior map's
object labels are not inherited in this ablation. Use the same baseline map
and capture for both models. Structural/base anchor preservation remains.

`label-instances --input PATH --output DIR --model MODEL` directly runs the
label stage only. The result contract is `annotation_audit.json` with
`objects[instance_id] = {status, category, evidence_refs}`. No coordinates or
region edits may be returned by the annotator. Logs record actual local input
and output tokens, cache hits and time separately from GPT provider usage.
Model-specific caches are keyed by frozen input, prompt, evidence and weight
identity. Stage timings are included in the mapping performance instrumentation.

The first GPU smoke test should check the pinned Ultralytics SAM3 visual
predictor against the gated SAM 3.1 checkpoint, image mask alignment, Qwen3.8
generation with the local Transformers environment, memory and runtime. No
claim of higher segmentation accuracy, labeling accuracy, or successful
navigation until the actual A100 experiment. Compare the two annotation
audits before spatial review to isolate VLM recognition quality.
