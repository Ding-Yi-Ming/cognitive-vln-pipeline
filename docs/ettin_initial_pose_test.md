# Ettin-17M zero-shot candidate proposal: initial-pose check

Frozen map archive: `cognitive-vln-17DRP5sb8fy-3f1d59e-map-qwen9b-map-only.zip`.
Model: official `cross-encoder/ettin-reranker-17m-v1`, pinned revision
`9e4aa35321a6dd1a43ca313f500c4b4f7cfb5cc6`, AVX2 quantized ONNX backbone
plus original CLS/Dense/LayerNorm/Dense head. CPU, two threads, batch 16,
max combined token length 384. Weight bytes 17,393,307; with tokenizer 20,976,634.

Scope: 12 systematically sampled episodes (every seventh sorted episode-file
path among 81) plus three same-start sink cases; 14 distinct episodes. Candidate
replay uses the frozen graph and logged initial pose, without live depth or Qwen.
Compare current default rules and learned ranking, not two closed-loop SRs.
Historical first movement retention is a proxy only, not ground-truth recall.

| Metric (14 unique cases) | Rules | Ettin |
|---|---:|---:|
| Average movement candidates | 5.86 | 8.00 |
| Historical successful first movement present | 10/10 | 3/10 |
| Mean candidate pipeline CPU wall time | 0.52 s | 4.86 s |

Ettin mean checked pool: 127.14 nodes; mean text formatting + scoring time: 0.85 s.
Systematic sample alone: historical successful first movement retained 9/9 vs 2/9.

| Episode | Historical SR3 | g00126 learned rank | g00130 learned rank |
|---|---:|---:|---:|
| 10154 | 0 | 16 | 2 |
| 10155 | 0 | 14 | 1 |
| 10156 | 1 | 6 | 8 |

`g00130` is the mapped sink approach in the public bathroom; old archived
candidate lists omitted it for all three. `g00126` is the entrance-area approach
used by the successful 10156 trajectory. The model proposes the sink route, but
also assigns high scores to irrelevant points and sometimes remote endpoints.
Some alternative nodes may also be good; retention alone cannot show failure.

Conclusion: experimental backend only, not the default. No validated SR change;
full evaluation requires the original scene assets/capture, simulator and Qwen.
No map edits, navigation GPT calls, extra images, or fine-tuning. See README for
reproduction. Raw rank logs generated under `artifacts/ettin_initial_pose/`.

Validation: 44 focused tests passed; whole suite 436 passed, 1 skipped, 15 failed.
The same 15 failures reproduce on unchanged HEAD (433 passed, 1 skipped), so no
new failures were introduced.
