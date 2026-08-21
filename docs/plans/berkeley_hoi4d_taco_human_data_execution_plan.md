# Berkeley HOI4D + TACO Human Data Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Execute inline because subagent delegation was not requested.

**Goal:** Download the approved annotation-first HOI4D/TACO subset, extend the existing human-Ego processor for the real schemas, produce Reach/Push-derived artifacts, and publish reproducible processing documentation and reports.

**Architecture:** Reuse `scripts/vla/build_scenario_catalog.py` and its canonical-event, feasibility, atomic-output, and SHA256 path. Obtain official instruction repositories as HTTP archives rather than Git clones, download only separately available annotation/index/pose archives within the approved limits, then add two strict source adapters driven by observed schemas.

**Tech Stack:** Python 3.11 standard library, pytest, curl, tar/unzip, JSON/JSONL/CSV, SHA256.

**Spec:** `docs/design/berkeley_humanoid_lite_hoi4d_taco_human_ego_design.md`

## Global Constraints

- Do not run any Git command or create a worktree.
- Store dataset bytes under `/data/kk/berkeley_ego_data`, never under the source repository.
- Use official URLs first; do not use a third-party mirror without matching license, file inventory, and content hash.
- Download metadata/annotations first. Do not download full RGB-D, allocentric video, point clouds, or segmentation masks.
- Do not automatically download a media archive larger than 200 GB or a pose/model archive larger than 20 GB.
- Do not turn human pose, RGB-D, MANO, or object trajectories into Berkeley 10D/13D actions.
- Keep Phase 1 limited to Reach/Push. Do not run Isaac, RLInf, MuJoCo, WBC, training, or hardware.
- Preserve current V1 mapping. Add V2 only if the observed official vocabularies require new deterministic aliases.
- Download and processing outputs are immutable/versioned; refuse overwrite and publish only after validation.

---

### Task 1: Official inventory, license snapshots, and storage gate

**Files:**
- Create outside repository: `/data/kk/berkeley_ego_data/{raw,manifests,derived,media,reports}`
- Create outside repository: `/data/kk/berkeley_ego_data/manifests/download_inventory.json`
- Create outside repository: `/data/kk/berkeley_ego_data/manifests/licenses/*`

**Interfaces:**
- Consumes: official HOI4D/TACO project pages, instruction archives, license deeds, and download links.
- Produces: immutable license snapshots plus an inventory containing source URL, final URL without query secrets, size, timestamp, and local target.

- [ ] **Step 1: Create explicit external directories** with `install -d`; do not create dataset directories inside the repository.
- [ ] **Step 2: Download official project, instruction, and license pages** with `curl --fail --location --retry 3` into `.part` files and rename after non-empty validation.
- [ ] **Step 3: Probe official annotation/index/pose download links** using HEAD or a zero-byte range request; record redirect target with query removed, Content-Length, ETag, and Last-Modified.
- [ ] **Step 4: Enforce storage limits** by comparing declared sizes with 20 GB pose/model and 200 GB media limits plus the design's free-space margin.
- [ ] **Step 5: Emit `download_inventory.json`** sorted by source and artifact name; credentials, cookies, and signed URL query strings are forbidden.

### Task 2: Annotation-first download and safe extraction

**Files:**
- Create outside repository: `/data/kk/berkeley_ego_data/raw/hoi4d/*`
- Create outside repository: `/data/kk/berkeley_ego_data/raw/taco/*`
- Create outside repository: `/data/kk/berkeley_ego_data/manifests/checksums/downloaded_sha256.txt`
- Create outside repository: `/data/kk/berkeley_ego_data/reports/download_report.json`

**Interfaces:**
- Consumes: approved rows from `download_inventory.json`.
- Produces: verified official instruction/annotation/index data and a download report with actual byte size and SHA256.

- [ ] **Step 1: Download approved files resumably** to `.part` using `curl --continue-at -`; never overwrite an existing validated final file.
- [ ] **Step 2: Compare actual and declared sizes** and compute SHA256 before any extraction.
- [ ] **Step 3: List every archive without extracting** and reject absolute paths, `..`, links escaping the target, duplicate normalized names, excessive file counts, or unsafe expanded size.
- [ ] **Step 4: Extract each safe archive to a sibling temporary directory** and atomically rename it after validating required files.
- [ ] **Step 5: Emit `download_report.json`** with downloaded/skipped/blocked artifacts, source URLs without query strings, actual bytes, SHA256, and block reasons.

### Task 3: Observe real schemas and freeze source fixtures

**Files:**
- Create: `tests/vla/fixtures/hoi4d_action_minimal.json`
- Create: `tests/vla/fixtures/taco_sequences_minimal.json`
- Create outside repository: `/data/kk/berkeley_ego_data/reports/source_schema_inventory.json`

**Interfaces:**
- Consumes: extracted official definitions, release/index files, action annotations, sequence lists, and split files.
- Produces: a field/type/vocabulary inventory and small non-media fixtures containing only the minimum official structure required for parser tests.

- [ ] **Step 1: Enumerate real HOI4D paths and JSON shapes** without loading video/depth; record event/time/category/task fields and participant IDs.
- [ ] **Step 2: Enumerate real TACO list and split formats**; verify actual triplet component ordering and exactly-one-split membership.
- [ ] **Step 3: Emit sorted verb/object/triplet counts** and SHA256-bound input paths in `source_schema_inventory.json`.
- [ ] **Step 4: Create minimal de-identified fixtures** with `apply_patch`; retain field names and types but no images, credentials, or biometric data.

### Task 4: Add HOI4D/TACO adapters with TDD

**Files:**
- Modify: `scripts/vla/build_scenario_catalog.py`
- Modify: `tests/vla/test_build_scenario_catalog.py`
- Create only if required by observed vocab: `configs/vla/ego_semantic_mapping_v2.json`

**Interfaces:**
- Produces: `parse_hoi4d_root(root, source_record, mapping, split_registry) -> list[dict]` and `parse_taco_root(root, source_record, mapping) -> list[dict]`.
- CLI adds: `--hoi4d-root`, `--taco-root`, and optional `--hoi4d-split-registry`.
- Outputs add: `hoi4d_sequence_uids.txt` and `taco_sequence_uids.txt`.

```python
events = parse_hoi4d_root(root, source_record, mapping, split_registry)
assert events[0]["split_group"] == events[0]["participant_id"]

events = parse_taco_root(root, source_record, mapping)
assert events[0]["split"] in {"train", "test_1", "test_2", "test_3", "test_4"}
```

```bash
.venv/bin/python -m pytest -q tests/vla/test_build_scenario_catalog.py
```

- [ ] **Step 1: Write failing tests** for real fixture parsing, deterministic IDs, participant/source split groups, official TACO split preservation, malformed schema/time/list membership, and source-record matching.
- [ ] **Step 2: Run focused tests** and verify failures are caused by missing adapters/CLI flags.
- [ ] **Step 3: Extend canonical-event creation minimally** with an explicit split-group override while preserving all existing parsers.
- [ ] **Step 4: Implement strict root walkers and parsers** for only the observed official paths and file types; fail closed on unknown required shapes.
- [ ] **Step 5: Extend pipeline bookkeeping and UID outputs** without changing existing output semantics or accepting unused source records.
- [ ] **Step 6: Add mapping V2 only when inventory proves V1 insufficient**; aliases must be explicit and covered by accepted/rejected tests.
- [ ] **Step 7: Re-run all focused tests** and require zero failures.

### Task 5: Real processing, split registry, and quality report

**Files:**
- Create outside repository: `/data/kk/berkeley_ego_data/manifests/splits/hoi4d_split_registry_v1.json`
- Create outside repository: `/data/kk/berkeley_ego_data/manifests/sources/{hoi4d,taco}.json`
- Create outside repository: `/data/kk/berkeley_ego_data/derived/scenario_catalog/human_v1/*`
- Create outside repository: `/data/kk/berkeley_ego_data/reports/human_data_processing_report.md`

**Interfaces:**
- Consumes: verified raw annotation roots, source records, license snapshots, mapping, and deterministic split registry.
- Produces: canonical/rejected/scenario JSONL, UID lists, processing report JSON, and a human-readable acceptance report.

- [ ] **Step 1: Freeze HOI4D 7/1/1 participant split** using the spec's salted SHA256 ordering and bind it to release SHA256.
- [ ] **Step 2: Write complete source records** using observed versions/timestamps, license paths, benchmarks, splits, and noncommercial scope.
- [ ] **Step 3: Run the processor into a new versioned output directory** and verify atomic publication.
- [ ] **Step 4: Re-run into a second temporary output** and require identical output SHA256 values.
- [ ] **Step 5: Validate accounting, duplicates, finite values, split isolation, provenance, and task/rejection counts** against the design gates.
- [ ] **Step 6: Produce a deterministic stratified review sample**; report observed precision separately from unperformed human judgment and never claim the manual gate passed without review.
- [ ] **Step 7: Emit `human_data_processing_report.md`** with exact data coverage, accepted/rejected counts, limitations, blocked downloads, hashes, and next-stage readiness.

### Task 6: Documentation and final verification

**Files:**
- Modify: `docs/design/berkeley_humanoid_lite_human_ego_data_processing.md`
- Create: `docs/design/berkeley_humanoid_lite_hoi4d_taco_data_processing.md`
- Create: `docs/design/berkeley_humanoid_lite_hoi4d_taco_processing_report.md`

**Interfaces:**
- Documents exact official URLs, directory layout, resume/recovery commands, schemas, CLI invocation, outputs, hashes, quality results, and blocked/manual gates.

- [ ] **Step 1: Write the operator method** using only commands actually exercised and paths actually produced.
- [ ] **Step 2: Write the repository report** from generated JSON/Markdown reports; distinguish downloaded, processed, blocked, and not-run work.
- [ ] **Step 3: Update the prior Ego processing document** so current source/tool status and route A replace stale Ego4D-only instructions without deleting historical options.
- [ ] **Step 4: Run focused pytest, compileall, JSON parsing, output-hash verification, Markdown fence/unfinished-marker/trailing-space checks, and relevant pure-data split tests.**
- [ ] **Step 5: Report exactly which external downloads, tests, and manual reviews ran or did not run.**
