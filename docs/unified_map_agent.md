# Task-integrated GPT Mapping Agent

Online capture can resume across Git commits when the scene, tasks, settings, policy, evidence protocol and state schemas match. The original run options and journal retain the starting commit. The capture manifest records the latest writer in `code_revision` and the ordered history in `code_revisions`. Frozen maps retain their existing revision and Schema 7 checks.

To continue an unfinished global pass only, use the original configuration and options with `python -m cognitive_vln.cli map --config "$CONFIG" --output "$ROOT" --resume --continue-global --capture-only`. This preserves the task trajectories and remaining budgets, resumes at the saved endpoint and stops before offline processing.

## Online decisions

GPT decides which problem to investigate, what evidence to collect, which destination to use and which claims the evidence supports. The controller measures depth and motion, deduplicates views, fills routine sensor gaps, plans paths, checks every step and enforces budgets. An approved destination stays active until arrival, a requested pause, a significant observation or an execution problem. Semantic events provide context. They do not require a room report or object inventory.

Each turn includes the instruction, current images, live map, recent intentions, measured outcomes, available operations and remaining budgets. Only `navigation` is required. The model can combine a primary operation with semantic changes, outstanding questions, task progress and asynchronous perception requests. It can also wait for a result and choose its next operation after seeing it.

| Operation | Effect |
| --- | --- |
| `EXECUTE_TASK_WAYPOINT`, `NAVIGATE_TO_VIEWPOINT` | Choose an offered movement or destination during the corresponding phase. |
| `NAVIGATE_TO_MAP_POINT` | Give `navigation.map_point` as normalized [u,v] on the complete displayed map. Omit target_id. The controller checks the exact cell, measured connectivity and initial step. It rejects the legend, obstacles and unknown or disconnected cells. |
| `REQUEST_SURVEY` | Select an available scan, survey, focused opening or repair review. |
| `RECALL_VIEW` | Select any key in `memory_views` as the target. Each value indexes `memory_poses` from zero. Check `recall_result` and the attached evidence on the next turn. |
| `REQUEST_PERCEPTION` | Submit perception requests and wait at the current pose for their results. |
| `UPDATE_MAP` | Record an evidence-based update, question or decision note without moving. |
| `STOP`, `COMPLETE_GLOBAL_COVERAGE`, `FINISH_PARTIAL`, `BLOCKED` | End a task, report verified coverage, explain remaining gaps when further observation has little value, or report an obstacle. |

Set `observe_after_m` to pause partway along a waypoint route. Use `observation_request` for a task detour and describe its expected knowledge. A new question need not be tied to an existing room or object. Only actual new evidence can resolve a gap. The H3 acquisition policy continues to select routine semantic views. Historical views support recognition only.

During navigation and global coverage the agent can edit regions alongside any decision. Use `boundary_edits` on a current measured RGB tile, or `map_boundary_edits` anywhere on the displayed floor. Plan points use [u,v] normalized over the entire image including its footer. Keep strokes above the footer. The controller checks both tools together and keeps physical navigation unchanged. For boundary confirmation and removal give only `op` and `id`.

The response schema separates room assessment from internal room identity. A region proposal index may only reference a decided region. Index zero selects `scene_understanding` and indices one through six select `region_updates` in order. Before finishing global coverage, check the displayed areas, room identities and ineffective lines. Use `UPDATE_MAP` to inspect changes if needed. The last observed layer and its annotations are saved in `capture/final-grid.jpg` and `capture/final-grid.json`. Capture stops here with `--capture-only`.

The final preview uses the terminal coverage check's connected cells. A room with verified visits in multiple areas exposes `inside_visits_by_area`, with one recall reference per frame. If a historical visit was misclassified, the agent can attach its image and use `map_updates` with `withdraw_inside_visit`, the room ID, the evidence reference and a reason. The frame retains its identity evidence and loses its inside claim across all camera directions. A recalled frame cannot establish a new inside visit.

Shared landmark fields are stored once in `landmark_defaults`. A single recall operation exposes the complete set of history keys. The token ledger uses Codex turn usage when available and tracks cache reads separately from text size estimates.

On validation failure GPT receives the rejected reply with the same images and aliases, plus the validation error. It replaces changed top-level fields in full or explicitly deletes optional fields via `omit_fields`. The complete result must pass validation before any proposal or action is committed. Corrections count toward the teacher call cap. The decision budget counts journaled decisions, including stationary tools. The main profile allows 12 per task, 40 during global coverage and 120 overall, with one correction per decision. A transport interruption preserves the active room for same-revision recovery.

## Evidence and processing

Online SAM and offline SAM share the run SQLite ProcessingLedger. Detection coverage is per evidence, actual image artifact, model/config fingerprint and category. Successful empty detections are complete, failed categories are retryable. Raw native masks and completion status commit transactionally before fusion. Photo-level completion is derived from all durable actual online tasks, including successful empty detections. Offline SAM skips the entire completed photo and replays its native masks; it does not fill Core45 or Detail195. The normal offline photo set is the existing H3/keyframe selection plus necessary online evidence; archived but unselected RGB-D is not a new SAM task. Selected unprocessed valid RGB-D photos use all 240 base prompts plus existing material aliases. There is no pre-SAM Qwen discovery pass. An explicit dense-pose ablation remains separate from normal mapping. Incomplete online photos recover only missing original requests under the same artifact/model fingerprint. Archived RGB is the default; re-rendering is experimental and disabled. Raw observations enter the existing MaskClustering/World fusion, not provisional fused clusters. Existing geometry, material and point-landmark safety policies remain.

In a full build, region freezing performs deterministic coverage, connectivity, ownership and evidence checks without a separate GPT review. It binds names to unique online identities supported by verified inside visits. Shared or ambiguous assignments stay uncertain and appear in the diagnostics. ReviewLedger continues to handle independent object reviews.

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
