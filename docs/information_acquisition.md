# Demand-driven information acquisition

Baseline efa88f05eb62a49a6d774a00db93a41a789989c6. One MapAgent,
one read-only information retrieval service, no new mapping or memory agent.
The first response is either a complete sufficient decision or a strict
information-only batch of at most eight requests. Exactly one supplementary
round is allowed by default. No movement, segmentation, semantic proposal or
map change is executed from an information-only response. The final decision
uses the same native operation and evidence validators, and stale revision or
budget exhaustion fails closed. Current task/adjacent room/registered evidence
and legal route references bound access; unknown IDs and arbitrary file
requests are unavailable. Missing data is not silently inferred. If necessary,
the final response can use a legitimate pending-gap observation action.

## Historical archive annotation (Task 516)
Source: scene1-GPT-Kimi-token-report-20261215.zip. Nine responses for ten
inputs; Kimi call 5 has no response. These are retrospective observations,
not ground truth of what a smaller initial context would have supported.
Long-term unknowns are not evidence of a need_more response.

| Call | Actual action | Evidence explicitly used in response | Remaining question or observed need |
|---|---|---|---|
| GPT 1 | motion:-30:1 | current view of opening, measured offered action | shower door and clearance not confirmed; continued task |
| GPT 2 | scan:-15 | oblique opening and constrained seating | better threshold alignment; actual scan requested |
| GPT 3 | motion:+0:1 | scan centered doorway, current RGB, measured action | portal verification requested, shower identity unresolved |
| GPT 4 | P7 | successful previous motion, coverage gain, furniture obstruction, known connected target | physical observation and portal verification |
| GPT 5 | P1 | previous gain of 165 cells, connected approach, visible doorway | physical observation and portal verification |
| Kimi 1 | motion:-30:1 | visible doorway adjacent to bedroom, measured action | shower door still unknown; continued task |
| Kimi 2 | motion:-30:1 | bedroom and separate adjacent doorway, offered safe move | shower door not observed; STOP premature |
| Kimi 3 | P2 | offered connected waypoint, visible route | connecting space still unseen |
| Kimi 4 | P5 | right/back view, partially visible shower enclosure, connected waypoint | portal verification requested, threshold not confirmed |
| Kimi 5 | no response | input only | not classifiable |

A later paired model replay must label sufficiency against the actual new
initial packet, not infer it from unresolved_questions. The target 80–90%
first-pass rate is an experimental goal, not a measured result. Actual Habitat
closed-loop quality, latency and provider-token savings remain to be tested.
The teacher uses stateless chat completions / isolated interactive calls, so
the final request retains mandatory current RGB/Grid/repair panels and sends
only requested historical attachments. Provider usage is measured separately
for both calls; no unsupported continuation or cache savings are claimed.
