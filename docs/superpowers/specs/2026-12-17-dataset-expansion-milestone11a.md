# Milestone 11A — Dataset Expansion Implementation Spec

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expand training data from 10,000 to 100,000 TinyStories examples, prepare expanded splits, encode with frozen tokenizer, and verify all integrity checks — WITHOUT starting model training.

**Architecture:** Stream 100,000 examples from Hugging Face TinyStories dataset using supervised subprocess for reliable Arrow cleanup, prepare deterministic 90/5/5 splits with existing hash methodology, encode with frozen 4096-entry tokenizer in separate `data/expanded100k/` directory, and verify all integrity checks.

**Tech Stack:** PyTorch 2.15.0, Hugging Face Tokenizers 0.23.3, Python 3.12.15, datasets library, Apple MPS/CPU.

**Spec:** Project handover document, approved decisions, technical corrections from user.

## Global Constraints

- Keep data and weights local. Never upload files or use paid services.
- Preserve existing `runs/pilot/` and `runs/pilot02/` directories unchanged.
- Do not modify model architecture.
- Do not retrain tokenizer (keep existing 4096-entry tokenizer frozen).
- Do not evaluate reserved test split.
- Preserve existing training/validation artifacts.
- Safe streaming import with supervised subprocess for Arrow cleanup.
- Prevent duplicate and cross-split data leakage.
- Same hash-based split methodology as before.
- Do not start model training.

---

## Issue 1: PyArrow Shutdown — Supervised Subprocess Solution

**Problem:** PyArrow 26.0.1 thread pool doesn't shut down cleanly after streaming. `pa.shutdown()` doesn't exist in this version.

**Solution:** Run the import in a supervised subprocess with timeout. The subprocess handles streaming and explicit cleanup; the parent monitors for completion or timeout.

**Implementation approach:**
1. Create a standalone import script that can run as subprocess
2. Parent process launches subprocess with timeout (e.g., 30 minutes)
3. Subprocess uses streaming=True, explicit iteration, manual cleanup
4. Subprocess writes results to temp file, then atomic replace
5. Parent verifies completion (exit code 0) vs timeout (terminate)
6. Parent verifies output file integrity (line count, SHA-256)

**Requirements:**
- Explicit document limit of 100,000
- Same pinned TinyStories revision: `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`
- Upstream training split only
- Separate output path: `data/expanded100k/raw/tinystories-100k.jsonl`
- Progress reporting every 5,000 documents
- Record actual document count
- Verify file integrity and SHA-256
- Distinguish successful completion from interrupted download or stall
- Never treat incomplete download as successful
- Preserve original dataset
- Never terminate unrelated processes

---

## Issue 2: Frozen Tokenizer Compatibility — Explicit Encoding Mode

**Problem:** `ned/tokenize.py` `encode()` function checks that the training split hash matches the tokenizer's training corpus hash. The symlink approach would conflict with this check.

**Solution:** Add explicit frozen-tokenizer encoding mode that:
- Loads tokenizer from one directory (the frozen tokenizer location)
- Reads prepared splits from a different directory (expanded splits)
- Writes encoded output to a different directory (expanded encoded)
- Bypasses the training split hash check while preserving all other integrity checks

**Implementation:** Add `--frozen-tokenizer` flag to `ned.tokenize encode` that accepts:
- `--tokenizer-dir`: directory containing frozen tokenizer.json + tokenizer.meta.json
- `--splits-dir`: directory containing expanded prepared splits
- `--output-dir`: directory for expanded encoded output

All other integrity checks preserved:
- Verify tokenizer SHA-256 before encoding
- Record new corpus hashes independently
- Verify every encoded token ID within 0-4095
- Verify BOS and EOS boundaries
- Verify exact text round trips

---

## Issue 3: Training Data Directory — `--data-dir` CLI Support

**Problem:** Current training CLI hardcodes `data_dir: str = "data"` in TrainConfig.

**Solution:** Add `--data-dir` CLI argument that flows through:
1. `TrainConfig.data_dir` (already exists as field)
2. `Trainer` → `BatchSampler` 
3. Checkpoint metadata (dataset_split_hashes)
4. Dataset fingerprint verification

**Implementation:**
- Add `--data-dir` to `ned.train` argument parser
- Pass through to `TrainConfig`
- Verify it's used by `Trainer` → `BatchSampler`
- Record in checkpoint `dataset_split_hashes`
- Add regression test proving explicit dataset selection works

---

## Issue 4: Validation Benchmark — Explicit Benchmark Selection

**Problem:** Symlinks are fragile and bypass fingerprint checks.

**Solution:** Add `--benchmark-dir` to `ned.evaluate` for explicit external benchmark evaluation:

- Load benchmark tokenizer fingerprint from benchmark dir
- Verify benchmark file integrity (SHA-256)
- Record both checkpoint training dataset provenance AND evaluation dataset provenance
- Explicitly identify external benchmark was used in output JSON
- Never globally disable fingerprint checks
- Preserve normal checkpoint compatibility checks

---

## PHASE 1 — CORRECT THE IMPLEMENTATION PLAN

### Task 1: Fix PyArrow Shutdown — Supervised Subprocess Import

**Files:**
- Create: `ned/import_tinystories_subprocess.py` (standalone subprocess script)
- Modify: `ned/import_tinystories.py` (add subprocess launcher)

**Interfaces:**
- Consumes: `datasets.load_dataset` with streaming=True
- Produces: `data/expanded100k/raw/tinystories-100k.jsonl` + `.source.json`

- [ ] **Step 1:** Create standalone subprocess script `ned/import_tinystories_subprocess.py`
  - Accepts: `--output`, `--revision`, `--limit`, `--progress-every`
  - Uses `datasets.load_dataset(..., streaming=True)`
  - Writes to temp file, atomic replace
  - Explicit cleanup, progress every 5,000 docs
  - Returns exit code 0 on success, non-zero on failure

- [ ] **Step 2:** Modify `ned/import_tinystories.py` to launch subprocess
  - Add `--subprocess-timeout` argument (default 1800 seconds)
  - Launch subprocess with timeout
  - On timeout: terminate subprocess, raise error
  - On non-zero exit: raise error with stderr
  - On success: verify output file (line count, SHA-256)
  - Preserve original behavior as fallback

- [ ] **Step 3:** Test with 1,000 examples first
- [ ] **Step 4:** Run full 100,000 import
- [ ] **Step 5:** Verify output integrity

### Task 2: Add Frozen-Tokenizer Encoding Mode

**Files:**
- Modify: `ned/tokenize.py`

**Interfaces:**
- Consumes: frozen tokenizer directory, expanded splits directory
- Produces: expanded encoded directory

- [ ] **Step 1:** Add `--frozen-tokenizer` subcommand flag to `encode`
- [ ] **Step 2:** Add arguments: `--tokenizer-dir`, `--splits-dir`, `--output-dir`
- [ ] **Step 3:** Implement encoding logic that:
  - Loads tokenizer from `--tokenizer-dir`
  - Verifies tokenizer SHA-256
  - Reads splits from `--splits-dir`
  - Writes encoded output to `--output-dir`
  - Bypasses training split hash check
  - Preserves all other integrity checks (token range, BOS/EOS, round-trip)
- [ ] **Step 4:** Test with expanded splits

### Task 3: Add `--data-dir` CLI Support to Training

**Files:**
- Modify: `ned/train.py`

**Interfaces:**
- Consumes: `--data-dir` CLI argument
- Produces: TrainConfig with data_dir, passed to Trainer → BatchSampler

- [ ] **Step 1:** Add `--data-dir` argument to argument parser (already exists in TrainConfig)
- [ ] **Step 2:** Verify it flows through TrainConfig → Trainer → BatchSampler
- [ ] **Step 3:** Verify checkpoint records dataset_split_hashes from selected data dir
- [ ] **Step 4:** Add regression test proving explicit dataset selection

### Task 4: Add External Benchmark Support to Evaluation

**Files:**
- Modify: `ned/evaluate.py`

**Interfaces:**
- Consumes: `--benchmark-dir` CLI argument
- Produces: evaluation results with explicit benchmark provenance

- [ ] **Step 1:** Add `--benchmark-dir` argument
- [ ] **Step 2:** Implement benchmark verification:
  - Load benchmark tokenizer fingerprint
  - Verify benchmark file integrity
  - Record both checkpoint training dataset AND benchmark dataset provenance
- [ ] **Step 3:** Explicitly identify external benchmark in output JSON
- [ ] **Step 4:** Preserve normal checkpoint compatibility checks

---

## PHASE 2 — EXPANDED DATASET

### Task 5: Import 100,000 TinyStories Examples

**Files:**
- Run: `python -m ned.import_tinystories --output data/expanded100k/raw/tinystories-100k.jsonl --revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64 --limit 100000`

**Verification:**
- [ ] Total imported documents = 100,000
- [ ] Retained and rejected documents counted
- [ ] Duplicate count
- [ ] Empty/malformed document count
- [ ] SHA-256 recorded
- [ ] Import duration recorded
- [ ] Manual inspection of 5 representative stories

### Task 6: Prepare Deterministic 90/5/5 Splits

**Files:**
- Run: `python -m ned.prepare --input data/expanded100k/raw/tinystories-100k.jsonl --output data/expanded100k/splits`

**Verification:**
- [ ] Train: ~90,000 stories
- [ ] Valid: ~5,000 stories  
- [ ] Test: ~5,000 stories
- [ ] Actual proportions recorded
- [ ] No exact text overlap between splits
- [ ] No original validation story in expanded training
- [ ] No original test story in expanded training
- [ ] Original validation/test files unchanged
- [ ] All source/output file hashes recorded

### Task 7: Encode with Frozen Tokenizer

**Files:**
- Copy frozen tokenizer: `cp data/tokenizer.json data/expanded100k/tokenizer.json` and `.meta.json`
- Run: `python -m ned.tokenize --data-dir data/expanded100k encode` (or use frozen-tokenizer mode)

**Verification:**
- [ ] Frozen tokenizer SHA-256 matches: `fddce2e4d0b03685e96ab685f6e5fc5125dece2318949adb32414e5ad1f5ff66`
- [ ] Encoded token counts recorded
- [ ] All token IDs within 0-4095
- [ ] BOS/EOS boundaries verified
- [ ] Exact round-trip verified for all documents
- [ ] Disk usage recorded
- [ ] All source/output file hashes recorded

### Task 8: Verify No Leakage and Preservation

**Verification:**
- [ ] Original `data/encoded/` files unchanged
- [ ] Original `data/tokenizer.json` unchanged
- [ ] Original `runs/pilot/` and `runs/pilot02/` unchanged
- [ ] No cross-split leakage (hash-based methodology)
- [ ] Frozen tokenizer fingerprint unchanged

---

## PHASE 3 — TESTING

### Task 9: Run All Existing 162 Tests

- [ ] `python -m pytest -q` → 162 passed

### Task 10: Add Regression Tests

**Files:**
- Create: `tests/test_import_tinystories_subprocess.py`
- Create: `tests/test_tokenize_frozen.py`
- Create: `tests/test_train_datadir.py`
- Create: `tests/test_evaluate_benchmark.py`
- Modify: `tests/test_data.py` (expanded loader test)

**Test Coverage:**
- [ ] Frozen-tokenizer encoding on different corpus
- [ ] Tokenizer integrity mismatch rejection
- [ ] Explicit training dataset selection
- [ ] External benchmark compatibility
- [ ] Prevention of cross-split leakage
- [ ] Preservation of original artifacts
- [ ] Incomplete import detection
- [ ] Importer completion and timeout handling
- [ ] Expanded data loader compatibility

### Task 11: Verify Expanded Data Loader

**Verification:**
- [ ] `BatchSampler` with `data_dir=data/expanded100k` works
- [ ] Real expanded training batch: Input (2, 256), Target (2, 256), torch.long
- [ ] `torch.equal(x[:, 1:], y[:, :-1])` verified
- [ ] No optimizer updates (just data loading test)

---

## PHASE 4 — FINAL REPORT

### Task 12: Structured Comparison Report

**Files:**
- Modify: `PROGRESS.md`
- Modify: `README.md`
- Modify: `docs/superpowers/plans/2026-12-17-dataset-expansion-milestone11a.md`

**Comparison Table:**

| Metric | Original (10K) | Expanded (100K) |
|--------|----------------|-----------------|
| Total stories imported | 10,000 | 100,000 |
| Train stories | 9,025 | ~90,000 |
| Valid stories | 485 | ~5,000 |
| Test stories | 490 | ~5,000 |
| Train tokens | 2,007,183 | ~20,000,000 |
| Valid tokens | 106,069 | ~1,000,000 |
| Test tokens | 109,071 | ~1,000,000 |
| Vocabulary size | 4,096 | 4,096 (frozen) |
| Disk usage (encoded) | ~4.4 MB | ~44 MB |
| Train/valid/test proportions | 90/5/5 | 90/5/5 |
| Duplicate rejections | N | N |
| Empty/malformed rejections | N | N |
| Import duration | N | N |
| Encoding duration | N | N |
| Tokenizer SHA-256 | fddce2e4... | fddce2e4... (same) |
| Validation leakage check | N/A | PASS |
| Test leakage check | N/A | PASS |
| Test suite | 162 passed | 162+ passed |

### Task 13: Update Documentation and Commit

- [ ] Update `PROGRESS.md` with Session 12
- [ ] Update `README.md` with expanded dataset usage
- [ ] Update implementation plan with actual results
- [ ] Commit reviewed source code, tests, documentation
- [ ] Do NOT commit datasets, tokenizer artifacts, model weights, experiment outputs
- [ ] Do NOT push without approval

---

## STOP CONDITIONS

**STOP after Milestone 11A dataset expansion is complete.**

Do NOT:
- Start the 2442-update training run
- Perform full-model training
- Change the model architecture
- Evaluate the reserved test split
- Push without approval

Wait for user approval before Milestone 11B.