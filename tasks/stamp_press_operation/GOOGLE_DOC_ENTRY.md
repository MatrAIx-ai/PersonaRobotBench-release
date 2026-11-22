# Task 51 entry — Personalized Stamp Press Operation

Public task ID: **51**. Contributor: **Yuan**. The committed raw physical evidence retains its original capture metadata.

## Task-table row

| Task | Task Name | Instruction | Personalization | Status |
|---|---|---|---|---|
| Task 51 | Personalized Stamp Press Operation | “Use the stamp press for me.” | One shallow, brief press vs. one deeper, sustained press; both finish released | Implemented |

## Task 51: Personalized Stamp Press Operation (Yuan)

Two users share a tabletop mechanical stamp press and use the same robot assistant. Its broad contact platen has a passive spring return and starts released. A rigid blank-card fixture provides context; the task models operating the press, not creating an ink impression. The robot receives the same instruction:

**“Use the stamp press for me.”**

**User A prefers:** Make one shallow, brief press, then release the platen.

**User B prefers:** Make one deeper press, hold it continuously for longer, then release the platen.

The initial scene, mechanism, robot initialization and instruction are identical for both users. Both finish with the platen released, but the required compression depth and continuous hold duration differ. The correct behavior cannot be identified from the final mechanism state alone.

**Success criteria:** A binary persona check requires exactly one contact-driven press-and-release cycle whose peak depth and uninterrupted hold duration meet the current user's bands. Excessive depth, an extra cycle, insufficient continuous dwell, excessive accumulated dwell or an unreleased/unsettled platen fails. A separate persona-independent progress score tracks generic press-cycle stages: a press, reaching at least the shallow depth, and released settling.

**Goal:** Same mechanism + same instruction + different operating preference → different correct compression and hold history, despite the same released final state.

**Implementation and scope:** `tasks/stamp_press_operation/`. Fixed-base Unitree G1 with native three-finger hands and a passive horizontal spring-return platen. Ink transfer, paper deformation and impression quality are not simulated. An elastic spring-load estimate is derived from displacement; it is not measured hardware force. The scripted baseline receives explicit persona and exact simulator state. The common-runner interface supplies proprioception, persona and optional RGB to external policies; no learned-policy performance is claimed.

**Relation to existing tasks:** Design 91 personalizes cabinet-closing speed with the same final state, task 108 selects discrete volume-button presses, and designs 22/66–69 already evaluate temporal or contact history. This task specifically personalizes depth and continuous dwell in one passive press cycle. Task 33 prepares a drill-press table and stock with the spindle off; it does not perform a press cycle.

**Evidence record:** [Task definition and run commands](README.md), [paired episode index](runtime_report.json), [initial scene](previews/persona_a_initial.png), [A rollout](previews/persona_a_rollout.mp4), [B rollout](previews/persona_b_rollout.mp4), [depth/dwell plot](previews/physical_trace.png), and [reports/traces](records/). Validate the final source/artifact record with `python3 -B tasks/stamp_press_operation/verify_delivery.py`. Replace these relative links with accessible repository URLs at the manually submitted revision before pasting. The measured trajectory, rather than a released final screenshot, establishes the A/B difference.
