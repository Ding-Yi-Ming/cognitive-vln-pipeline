# Task-integrated GPT Mapping Agent — V6 implementation and acceptance status

This is an engineering implementation, not a claim of completed experimental validation. V6 builds on main at f639d15. Use a fresh run directory. Frozen map remains Schema 7.

## Runtime architecture

H3 is the only normal semantic evidence selection mechanism; raw RGB is retained separately for evidence overrides. A cognition event manager gates joint GPT reasoning. GPT can propose open-vocabulary landmarks, normalized by the existing vocabulary policy before SAM, and request observations or safe actions. Unsupported labels remain hypotheses. The fixed task endpoint does not trigger a local post-task exploration loop; the final task retains a global coverage phase.

Online SAM and offline SAM share the run SQLite ProcessingLedger. Detection coverage is per evidence, actual image artifact, model/config fingerprint and category. Successful empty detections are complete, failed categories are retryable. Raw native masks and completion status commit transactionally before fusion. Photo-level completion is derived from all durable actual online tasks, including successful empty detections. Offline SAM skips the entire completed photo and replays its native masks; it does not fill Core45 or Detail195. The normal offline photo set is the existing H3/keyframe selection plus necessary online evidence; archived but unselected RGB-D is not a new SAM task. Selected unprocessed valid RGB-D photos use all 240 base prompts plus existing material aliases. There is no pre-SAM Qwen discovery pass. An explicit dense-pose ablation remains separate from normal mapping. Incomplete online photos recover only missing original requests under the same artifact/model fingerprint. Archived RGB is the default; re-rendering is experimental and disabled. Raw observations enter the existing MaskClustering/World fusion, not provisional fused clusters. Existing geometry, material and point-landmark safety policies remain.

ReviewLedger reuses exact evidence/mask/model/prompt/overlay-compatible independent reviews. Changed or ambiguous associations remain reviewable. Region and portal candidates are reused when valid; missing or conflicting scopes go through targeted repair. Valid scopes survive failure of other scopes, which produces a diagnostic partial spatial artifact and blocks full freeze.

The frozen payload records ledger table hashes, lineage ambiguity, pending knowledge gaps and coverage status. Unresolved hypotheses and references do not become executable geometry. Token and processing audit files track work and reuse.

## Acceptance limitations

- The full CPU suite is being checked by the committed GitHub Actions workflow (compileall, collect-only and pytest). Do not interpret an implementation commit as a green test result.
- Full Habitat multi-room/Scene 17 runs, real SAM/Qwen/GPT inference, SR/SPL, GPU timings and the four-group comparative ablation have not been executed in this environment.
- Hard-crash recovery of an in-progress physical observation before capture manifest persistence, complete per-mask projection/admission audit, all taskbook F01–F88 failure scenarios, and validated cross-layer/active-observation behavior remain unverified.
- Exact review reuse is intentionally conservative; a changed evidence set can require re-review. Partial spatial diagnostic output is not a validated Schema 7 map.
- Raw image retention increases disk I/O and storage; measure net time and cost on a real run.

See the source history and Actions logs for actual tests. 

Matterport RGB-D is independently projected and clustered. Before native review, filter against confirmed Habitat landmarks by compatible centers (0.75 m, or 0.15 m for point landmarks), then by compatible measured surface union (10 cm, 80% coverage). Preserve protected glass, distinct pairs and unsupported views at admission. After semantic correction and same-source deduplication, repeat cross-source checks with confirmed labels and allow reverse surface coverage. Keep Habitat geometry separate and record eligible single-reference supplementary evidence.

Independent `rebuild-map` snapshots the capture's original SQLite processing ledger using SQLite backup, including committed WAL records. It replays completed online photos against the original capture RGB-D after checking file hashes and calibration, rather than starting a fresh detection ledger.
