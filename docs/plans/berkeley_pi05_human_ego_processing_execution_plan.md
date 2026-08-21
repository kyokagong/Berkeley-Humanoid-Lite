# Berkeley π0.5 Human Ego Processing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. This plan must be executed inline because subagent delegation was not requested.

**Goal:** Implement Phase 0–1 of `docs/design/berkeley_humanoid_lite_pi05_ego_vla_design.md`, ending with reproducible human Ego annotation processing and a detailed operator document.

**Architecture:** Reuse the official Ego4D/Ego-Exo4D download CLIs and add one standard-library processing CLI. The CLI parses official Ego4D FHO master, Ego4D GoalStep, and Ego-Exo4D keystep JSON, applies a versioned deterministic mapping, emits canonical events, rejects, Reach/Push scenario JSONL, filtered UID lists, and a hash-bound processing report.

**Tech Stack:** Python 3.11 standard library, pytest, JSON/JSONL, SHA256.

## Global Constraints

- Do not run Git commands or create a worktree.
- Do not download full videos; metadata/annotations first, then UID-filtered clips only.
- Human Ego data provides task semantics only and must never produce Berkeley joint action labels.
- Only fixed-base Reach and Push scenarios are accepted in this phase.
- Official structured annotations take priority; deterministic mapping is second; VLM output is outside this phase.
- Refuse unknown schemas, invalid time ranges, missing provenance, duplicate event IDs, split-group leakage, and output overwrite.
- Do not execute Isaac, RLInf training, CAN, motors, calibration, or other hardware operations.

---

### Task 1: Freeze the deterministic semantic mapping

**Files:**
- Create: `configs/vla/ego_semantic_mapping_v1.json`
- Test: `tests/vla/test_build_scenario_catalog.py`

**Interfaces:**
- Consumes: Ego narration/step strings.
- Produces: mapping version, supported verb aliases, unsupported reason aliases, object aliases, and asset templates.

- [ ] **Step 1: Write failing tests** that import `scripts.vla.build_scenario_catalog` and assert `load_mapping()` rejects an unknown version and accepts the checked-in V1 mapping.
- [ ] **Step 2: Run** `python -m pytest tests/vla/test_build_scenario_catalog.py -v` and verify failure is caused by the absent module.
- [ ] **Step 3: Add the minimal V1 mapping** with `reach`/`push`, `requires_grasp`, `requires_tool`, `unsupported_liquid`, `unsupported_articulation`, `unsupported_deformable`, `cylindrical_container`, and `rigid_block` entries.
- [ ] **Step 4: Add** `load_mapping(path: Path) -> dict[str, object]` with exact version and non-empty alias validation.
- [ ] **Step 5: Re-run the focused tests** and require PASS.

### Task 2: Parse official annotation structures into canonical events

**Files:**
- Create: `scripts/vla/build_scenario_catalog.py`
- Modify: `tests/vla/test_build_scenario_catalog.py`

**Interfaces:**
- Produces: `parse_ego4d_fho(document, source_record, mapping) -> list[dict]`, `parse_ego4d_goalstep(document, source_record, mapping) -> list[dict]`, and `parse_egoexo_keystep(document, source_record, mapping) -> list[dict]`.
- Canonical event keys: `event_id`, `source`, `source_uid`, `split_group`, `start_s`, `end_s`, `verb_raw`, `verb_canonical`, `object_raw`, `object_canonical`, `goal_text`, `preconditions`, `postconditions`, `hand_object_contact`, `confidence`, `license_ref`.

- [ ] **Step 1: Add failing tests** using embedded official-schema-shaped FHO, hierarchical GoalStep, and keystep fixtures. Assert source UIDs, leaf-step selection, absolute seconds, deterministic IDs, license reference, normalized push/reach labels, and `confidence is None`.
- [ ] **Step 2: Run the focused tests** and verify expected missing-function failures.
- [ ] **Step 3: Implement strict parsers** for `videos[].annotated_intervals[].narrated_actions[]` and `annotations.<take_uid>.segments[]`; reject malformed containers and invalid/non-finite time ranges.
- [ ] **Step 4: Implement deterministic phrase matching** with longest alias first and word-boundary matching; official `structured_verb` has precedence over free text.
- [ ] **Step 5: Re-run the focused tests** and require PASS.

### Task 3: Apply feasibility filtering and compile scenario catalog rows

**Files:**
- Modify: `scripts/vla/build_scenario_catalog.py`
- Modify: `tests/vla/test_build_scenario_catalog.py`

**Interfaces:**
- Produces: `classify_event(event, mapping) -> tuple[bool, str | None]` and `compile_scenario(event, mapping) -> dict`.
- Accepted families: `reach`, `push`; rejection reasons are stable strings.

- [ ] **Step 1: Add failing tests** for accepted Reach/Push, unsupported grasp/tool/liquid/articulation/deformable cases, unknown verb/object, source-invalid FHO actions, and duplicate event IDs.
- [ ] **Step 2: Run the focused tests** and verify classification/compiler failures.
- [ ] **Step 3: Implement the minimum feasibility rules** and compile deterministic scenario IDs, instruction templates, object asset ranges, initialization, success condition, and provenance.
- [ ] **Step 4: Add group isolation validation** so one source event and all its derivatives retain the same `split_group`.
- [ ] **Step 5: Re-run the focused tests** and require PASS.

### Task 4: Add the atomic processing CLI and reproducibility report

**Files:**
- Modify: `scripts/vla/build_scenario_catalog.py`
- Modify: `tests/vla/test_build_scenario_catalog.py`

**Interfaces:**
- CLI inputs: `--ego4d-fho`, `--ego4d-goalstep`, `--egoexo-keystep`, repeated `--source-record`, `--mapping`, `--output-dir`.
- CLI outputs: `canonical_events.jsonl`, `rejected_events.jsonl`, `scenario_catalog.jsonl`, `ego4d_video_uids.txt`, `egoexo_take_uids.txt`, `processing_report.json`.

- [ ] **Step 1: Add failing CLI tests** for deterministic sorted output, SHA256 fields, source-record matching, required license/version fields, unknown schema, and refusal to overwrite a non-empty output directory.
- [ ] **Step 2: Run the focused tests** and verify failures are due to missing CLI behavior.
- [ ] **Step 3: Implement processing in a sibling temporary directory** and rename only after every output validates, preventing partial publication.
- [ ] **Step 4: Emit counts by source/task/reason plus input, mapping, and output SHA256 values** without credentials or raw media paths beyond the supplied annotation paths.
- [ ] **Step 5: Run the focused tests** and require PASS.

### Task 5: Document and verify the complete human-data workflow

**Files:**
- Create: `docs/design/berkeley_humanoid_lite_human_ego_data_processing.md`

**Interfaces:**
- Documents prerequisites, license gate, directory creation, official CLI commands, source-record schema, processing CLI, output schemas, QA, manual review, UID-filtered video download, security, recovery, and handoff to Isaac scenario compilation.

- [ ] **Step 1: Write the operator document** with copyable commands and explicit current limitation that protected datasets require user-provided license/AWS credentials.
- [ ] **Step 2: Run the processing CLI against the test fixtures** and retain only temporary outputs outside the repository.
- [ ] **Step 3: Run** `python -m pytest tests/vla/test_build_scenario_catalog.py -v` and `python -m compileall -q scripts/vla/build_scenario_catalog.py`.
- [ ] **Step 4: Run the relevant existing VLA tests** for dataset split/manifest contracts.
- [ ] **Step 5: Scan both design documents** for incomplete markers, malformed fences, trailing whitespace, and contradictions; report that no Git command, protected download, simulator, training, or hardware command was run.
