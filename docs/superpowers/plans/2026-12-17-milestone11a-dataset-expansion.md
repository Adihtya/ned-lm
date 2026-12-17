# Milestone 11A — Dataset Expansion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expand training data from 10,000 to 100,000 TinyStories examples, prepare expanded splits, encode with frozen tokenizer, and verify all integrity checks — WITHOUT starting model training.

**Architecture:** Stream 100,000 examples from Hugging Face TinyStories dataset using supervised subprocess for reliable Arrow cleanup, prepare deterministic 90/5/5 splits with existing hash methodology, encode with frozen 4096-entry tokenizer in separate `data/expanded100k/` directory, and verify all integrity checks.

**Tech Stack:** PyTorch 2.15.0, Hugging Face Tokenizers 0.23.3, Python 3.12.15, datasets library, Apple MPS/CPU.

**Spec:** `docs/superpowers/specs/2026-12-17-dataset-expansion-milestone11a.md`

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

## Review Focus

1. **Incomplete import detection** — network failure, stall, or crash must not be accepted as successful completion; only accept after atomic completion manifest + independent SHA-256 verification.
2. **Arrow shutdown stall handling** — distinguish between successful import with stall vs incomplete import; only accept stalled import if completion manifest + integrity verification confirmed.
3. **Frozen tokenizer integrity** — verify original tokenizer SHA-256 unchanged before/after encoding; never retrain; preserve training provenance.
4. **Cross-split leakage** — verify zero exact text overlap between expanded training and original validation/test sets.
5. **Dataset selection integrity** — training CLI `--data-dir` must flow through TrainConfig → Trainer → BatchSampler → checkpoint metadata → fingerprint verification.

---

### Task 1: Supervised Subprocess Import Script

**Files:**
- Create: `ned/import_tinystories_subprocess.py`
- Modify: `ned/import_tinystories.py`

**Interfaces:**
- Consumes: `datasets.load_dataset` with streaming=True, pinned revision
- Produces: `data/expanded100k/raw/tinystories-100k.jsonl` + `.source.json` + completion manifest

- [ ] **Step 1: Write failing test for subprocess import completion detection**

```python
def test_subprocess_import_completion_detection(tmp_path):
    """Subprocess import writes atomic completion manifest on success."""
    # Launch subprocess import with small limit
    # Verify completion manifest written with correct count, sha256, revision
    # Verify parent can distinguish success vs timeout vs failure
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_import_tinystories_subprocess.py::test_subprocess_import_completion_detection -v`
Expected: FAIL with "module 'ned' has no attribute 'import_tinystories_subprocess'"

- [ ] **Step 3: Implement `ned/import_tinystories_subprocess.py`**

Standalone script that:
- Accepts `--output`, `--revision`, `--limit`, `--progress-every`, `--completion-manifest`
- Uses `datasets.load_dataset(DATASET, split="train", revision=revision, streaming=True)`
- Writes to temp file, atomic replace on completion
- Progress report every 5,000 docs to stderr
- After all docs written and flushed: write atomic completion manifest with:
  - `document_count`, `sha256`, `revision`, `dataset`, `split`, `limit`
  - `completion_status: "success"`
  - `timestamp`
- Explicit cleanup attempt (try/finally)
- Exit code 0 on success, non-zero on failure

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_import_tinystories_subprocess.py::test_subprocess_import_completion_detection -v`
Expected: PASS

- [ ] **Step 5: Modify `ned/import_tinystories.py` to launch subprocess**

- Add `--subprocess-timeout` (default 1800s) and `--shutdown-timeout` (default 60s)
- Launch subprocess with `subprocess.run(..., timeout=subprocess_timeout)`
- After completion (exit 0): wait up to `shutdown_timeout` for process termination
- On subprocess timeout: terminate, raise error with "import timeout"
- On non-zero exit: raise error with stderr
- On success: verify output file (line count == limit, SHA-256 matches manifest)
- Read and verify completion manifest independently
- Preserve original direct-import behavior as fallback (flag `--no-subprocess`)

- [ ] **Step 6: Test with 1,000 examples first**

Run: `python -m ned.import_tinystories --output data/expanded100k/raw/tinystories-test.jsonl --revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64 --limit 1000 --subprocess-timeout 60 --shutdown-timeout 30`
Expected: Success, completion manifest written, file integrity verified

- [ ] **Step 7: Run full 100,000 import**

Run: `python -m ned.import_tinystories --output data/expanded100k/raw/tinystories-100k.jsonl --revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64 --limit 100000 --subprocess-timeout 1800 --shutdown-timeout 120`
Expected: Success, 100,000 docs, completion manifest, SHA-256 recorded

- [ ] **Step 8: Commit**

```bash
git add ned/import_tinystories_subprocess.py ned/import_tinystories.py tests/test_import_tinystories_subprocess.py
git commit -m "feat: add supervised subprocess import for reliable Arrow cleanup"
```

---

### Task 2: Frozen-Tokenizer Encoding Mode

**Files:**
- Modify: `ned/tokenize.py`

**Interfaces:**
- Consumes: `--tokenizer-dir`, `--splits-dir`, `--output-dir`
- Produces: encoded splits in output dir with independent manifest

- [ ] **Step 1: Write failing test for frozen-tokenizer encoding**

```python
def test_frozen_tokenizer_encoding(tmp_path):
    """Encode splits with frozen tokenizer from separate directory."""
    # Create frozen tokenizer dir (copy from data/)
    # Create splits dir with expanded prepared data
    # Run encode with --frozen-tokenizer --tokenizer-dir --splits-dir --output-dir
    # Verify output manifest has independent hashes
    # Verify tokenizer SHA-256 unchanged
    # Verify all integrity checks pass (token range, BOS/EOS, round-trip)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tokenize_frozen.py::test_frozen_tokenizer_encoding -v`
Expected: FAIL with "unrecognized arguments: --frozen-tokenizer"

- [ ] **Step 3: Implement frozen-tokenizer mode in `ned/tokenize.py`**

- Add `frozen_encode` subcommand (or `--frozen-tokenizer` flag to `encode`)
- Arguments: `--tokenizer-dir`, `--splits-dir`, `--output-dir`
- Load tokenizer from `--tokenizer-dir`, verify SHA-256 matches frozen tokenizer
- Read prepared splits from `--splits-dir` (bypass training split hash check)
- Encode all splits, write to `--output-dir/encoded/`
- Write manifest with independent corpus hashes (not training split hash)
- Preserve all integrity checks: token range 0-4095, BOS/EOS boundaries, exact round-trip
- Record tokenizer SHA-256 in output manifest

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_tokenize_frozen.py::test_frozen_tokenizer_encoding -v`
Expected: PASS

- [ ] **Step 5: Add regression test for tokenizer integrity mismatch rejection**

```python
def test_frozen_tokenizer_mismatch_rejection(tmp_path):
    """Reject encoding if tokenizer SHA-256 differs from frozen tokenizer."""
    # Create corrupted tokenizer with different SHA-256
    # Run frozen encode
    # Expect ValueError: "Tokenizer fingerprint mismatch"
```

- [ ] **Step 6: Commit**

```bash
git add ned/tokenize.py tests/test_tokenize_frozen.py
git commit -m "feat: add frozen-tokenizer encoding mode for expanded dataset"
```

---

### Task 3: Training Data Directory CLI Support

**Files:**
- Modify: `ned/train.py`
- Modify: `ned/evaluate.py` (for consistency)

**Interfaces:**
- Consumes: `--data-dir` CLI argument
- Produces: TrainConfig.data_dir → Trainer → BatchSampler → checkpoint metadata

- [ ] **Step 1: Write failing test for explicit dataset selection**

```python
def test_train_explicit_datadir(tmp_path, tmp_data_dir):
    """Training with --data-dir uses selected dataset."""
    # Create expanded dataset dir with different data
    # Run train with --data-dir data/expanded100k
    # Verify BatchSampler loads from expanded data (different token counts)
    # Verify checkpoint dataset_split_hashes match expanded data
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_train_datadir.py::test_train_explicit_datadir -v`
Expected: FAIL (dataset not used or hash mismatch)

- [ ] **Step 3: Implement `--data-dir` flow through training pipeline**

- Verify `TrainConfig.data_dir` already exists (it does)
- Add `--data-dir` to argument parser (default: "data")
- Verify `Trainer` passes `config.data_dir` to `BatchSampler`
- Verify `Trainer._checkpoint_dict()` includes `dataset_split_hashes` from selected data dir
- Verify `Trainer._check_compatibility()` checks dataset hashes on resume

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_train_datadir.py::test_train_explicit_datadir -v`
Expected: PASS

- [ ] **Step 5: Add regression test for dataset fingerprint mismatch on resume**

```python
def test_resume_wrong_datadir_rejected(tmp_path):
    """Resume with different data_dir rejected."""
    # Train on default data, save checkpoint
    # Resume with --data-dir expanded100k
    # Expect ValueError: "Dataset split hash mismatch"
```

- [ ] **Step 6: Commit**

```bash
git add ned/train.py tests/test_train_datadir.py
git commit -m "feat: add --data-dir CLI support for explicit dataset selection"
```

---

### Task 4: External Benchmark Evaluation Support

**Files:**
- Modify: `ned/evaluate.py`

**Interfaces:**
- Consumes: `--benchmark-dir` CLI argument
- Produces: evaluation results with explicit benchmark provenance

- [ ] **Step 1: Write failing test for external benchmark evaluation**

```python
def test_evaluate_external_benchmark(tmp_path, tiny_checkpoint):
    """Evaluate checkpoint on external benchmark dataset."""
    # Create benchmark dir with different validation data
    # Run evaluate with --benchmark-dir
    # Verify output JSON records both checkpoint training dataset and benchmark dataset
    # Verify tokenizer compatibility checked
    # Verify benchmark file integrity checked
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_evaluate_benchmark.py::test_evaluate_external_benchmark -v`
Expected: FAIL with "unrecognized arguments: --benchmark-dir"

- [ ] **Step 3: Implement `--benchmark-dir` in `ned/evaluate.py`**

- Add `--benchmark-dir` argument (Path, default None)
- If provided:
  - Load benchmark tokenizer fingerprint, verify compatibility
  - Verify benchmark file integrity (SHA-256)
  - Create sampler from benchmark dir
  - Record both checkpoint training dataset provenance AND benchmark dataset provenance
  - Explicitly mark `external_benchmark: true` in output JSON
  - Include benchmark tokenizer SHA-256 and dataset SHA-256 in output
- Preserve normal checkpoint compatibility checks

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_evaluate_benchmark.py::test_evaluate_external_benchmark -v`
Expected: PASS

- [ ] **Step 5: Add regression test for benchmark tokenizer mismatch**

```python
def test_benchmark_tokenizer_mismatch_rejected(tmp_path, tiny_checkpoint):
    """Reject benchmark with incompatible tokenizer."""
    # Create benchmark with different tokenizer
    # Run evaluate with --benchmark-dir
    # Expect ValueError: "Tokenizer fingerprint mismatch"
```

- [ ] **Step 6: Commit**

```bash
git add ned/evaluate.py tests/test_evaluate_benchmark.py
git commit -m "feat: add --benchmark-dir for external validation evaluation"
```

---

### Task 5: Import 100,000 TinyStories Examples

**Files:**
- Run: `python -m ned.import_tinystories` with subprocess

- [ ] **Step 1: Create expanded dataset directory structure**

```bash
mkdir -p data/expanded100k/raw data/expanded100k/splits data/expanded100k/encoded
```

- [ ] **Step 2: Run 1,000-example test import**

Run: `python -m ned.import_tinystories --output data/expanded100k/raw/tinystories-test.jsonl --revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64 --limit 1000 --subprocess-timeout 60 --shutdown-timeout 30`
Expected: Success, completion manifest, 1000 docs

- [ ] **Step 3: Verify test import integrity**

- [ ] Line count == 1000
- [ ] SHA-256 matches completion manifest
- [ ] Completion status: "success"
- [ ] Source revision recorded
- [ ] No duplicate IDs

- [ ] **Step 4: Run full 100,000 import**

Run: `python -m ned.import_tinystories --output data/expanded100k/raw/tinystories-100k.jsonl --revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64 --limit 100000 --subprocess-timeout 1800 --shutdown-timeout 120`
Expected: Success, 100,000 docs, completion manifest

- [ ] **Step 5: Verify full import integrity**

- [ ] Actual document count = 100,000
- [ ] SHA-256 matches completion manifest
- [ ] Completion status: "success"
- [ ] Retained/rejected counts (duplicates, empty, malformed)
- [ ] Import duration recorded
- [ ] Manual inspection of 5 representative stories

- [ ] **Step 6: Commit import artifacts (local only, not to git)**

```bash
# These are data files, not committed
```

---

### Task 6: Prepare Deterministic 90/5/5 Splits

**Files:**
- Run: `python -m ned.prepare`

- [ ] **Step 1: Prepare expanded splits**

Run: `python -m ned.prepare --input data/expanded100k/raw/tinystories-100k.jsonl --output data/expanded100k/splits`
Expected: Success, splits created

- [ ] **Step 2: Verify split integrity**

- [ ] Train: ~90,000 stories, Valid: ~5,000, Test: ~5,000
- [ ] Actual proportions recorded
- [ ] No exact text overlap between splits (hash-based)
- [ ] No original validation story in expanded training (hash check)
- [ ] No original test story in expanded training (hash check)
- [ ] Original validation/test files unchanged
- [ ] All source/output file hashes recorded
- [ ] Split proportions 90/5/5 within tolerance

- [ ] **Step 3: Verify original validation/test preservation**

- [ ] `data/splits/valid.jsonl` unchanged
- [ ] `data/splits/test.jsonl` unchanged
- [ ] SHA-256 matches original

- [ ] **Step 4: Commit preparation artifacts (local only)**

---

### Task 7: Encode with Frozen Tokenizer

**Files:**
- Copy frozen tokenizer, run frozen-tokenizer encode

- [ ] **Step 1: Copy frozen tokenizer to expanded directory**

```bash
cp data/tokenizer.json data/expanded100k/tokenizer.json
cp data/tokenizer.meta.json data/expanded100k/tokenizer.meta.json
```

- [ ] **Step 2: Verify frozen tokenizer SHA-256 unchanged**

```bash
python -c "import json; print(json.load(open('data/expanded100k/tokenizer.meta.json'))['sha256'])"
```
Expected: `fddce2e4d0b03685e96ab685f6e5fc5125dece2318949adb32414e5ad1f5ff66`

- [ ] **Step 3: Run frozen-tokenizer encoding**

Run: `python -m ned.tokenize --data-dir data/expanded100k encode` (or frozen-tokenizer mode)
Expected: Success, encoded splits created

- [ ] **Step 4: Verify encoding integrity**

- [ ] Frozen tokenizer SHA-256 verified before encoding
- [ ] All token IDs within 0-4095
- [ ] BOS/EOS boundaries verified for all documents
- [ ] Exact round-trip verified for all documents
- [ ] Encoded token counts recorded
- [ ] Disk usage recorded
- [ ] All source/output file hashes recorded

- [ ] **Step 5: Verify tokenizer SHA-256 unchanged after encoding**

```bash
python -c "import json; print(json.load(open('data/expanded100k/tokenizer.meta.json'))['sha256'])"
```
Expected: Same SHA-256

---

### Task 8: Verify No Leakage and Preservation

- [ ] **Step 1: Verify original artifacts unchanged**

```bash
# Original encoded files
diff data/encoded/train.bin data/expanded100k/encoded/train.bin  # Should differ
# But originals must be unchanged
python -c "import hashlib; print(hashlib.sha256(open('data/encoded/train.bin','rb').read()).hexdigest())"
# Matches original manifest

# Original tokenizer
python -c "import json; print(json.load(open('data/tokenizer.meta.json'))['sha256'])"
# Matches fddce2e4d0b03685e96ab685f6e5fc5125dece2318949adb32414e5ad1f5ff66

# Original pilot checkpoints exist
ls runs/pilot/ runs/pilot02/
```

- [ ] **Step 2: Verify no cross-split leakage**

- [ ] No exact text overlap between expanded training and original validation
- [ ] No exact text overlap between expanded training and original test
- [ ] Hash-based methodology guarantees this

- [ ] **Step 3: Verify frozen tokenizer fingerprint unchanged**

- [ ] SHA-256 matches before and after encoding
- [ ] Training provenance preserved in tokenizer.meta.json

---

### Task 9: Run All Existing 162 Tests

- [ ] **Step 1: Run full test suite**

Run: `python -m pytest -q`
Expected: 162 passed

---

### Task 10: Add Regression Tests

**Files:**
- Create: `tests/test_import_tinystories_subprocess.py`
- Create: `tests/test_tokenize_frozen.py`
- Create: `tests/test_train_datadir.py`
- Create: `tests/test_evaluate_benchmark.py`
- Modify: `tests/test_data.py` (expanded loader test)

- [ ] **Step 1: Create test file for subprocess import**

Tests:
- Completion detection (success vs timeout vs failure)
- Completion manifest content (count, sha256, revision, status)
- Integrity verification (line count, sha256)
- Progress reporting
- Timeout handling (subprocess timeout vs shutdown timeout)
- Incomplete import detection (non-zero exit, missing manifest)

- [ ] **Step 2: Create test file for frozen-tokenizer encoding**

Tests:
- Encoding with frozen tokenizer from separate directory
- Tokenizer integrity mismatch rejection
- Bypass training split hash check
- Preserves all other integrity checks (token range, BOS/EOS, round-trip)
- Independent output manifest with corpus hashes

- [ ] **Step 3: Create test file for explicit dataset selection**

Tests:
- Training with --data-dir uses selected dataset
- BatchSampler loads from selected data dir
- Checkpoint dataset_split_hashes match selected data
- Resume with different data_dir rejected

- [ ] **Step 4: Create test file for external benchmark evaluation**

Tests:
- Evaluation on external benchmark dataset
- Benchmark tokenizer compatibility checked
- Benchmark file integrity checked
- Output records both checkpoint and benchmark provenance
- Benchmark tokenizer mismatch rejected

- [ ] **Step 5: Add expanded data loader test to test_data.py**

Tests:
- BatchSampler with data_dir=data/expanded100k works
- Real expanded batch: Input (2, 256), Target (2, 256), torch.long
- `torch.equal(x[:, 1:], y[:, :-1])` verified

- [ ] **Step 6: Run all new tests**

Run: `python -m pytest tests/test_import_tinystories_subprocess.py tests/test_tokenize_frozen.py tests/test_train_datadir.py tests/test_evaluate_benchmark.py tests/test_data.py -v`
Expected: All PASS

- [ ] **Step 7: Commit**

```bash
git add tests/test_import_tinystories_subprocess.py tests/test_tokenize_frozen.py tests/test_train_datadir.py tests/test_evaluate_benchmark.py tests/test_data.py
git commit -m "test: add regression tests for dataset expansion features"
```

---

### Task 11: Verify Expanded Data Loader

- [ ] **Step 1: Test BatchSampler with expanded data**

Run: `python -c "
from ned.data import BatchSampler
sampler = BatchSampler(data_dir=Path('data/expanded100k'), context_length=256, seed=42)
x, y = sampler.train_batch(2)
print('Input:', x.shape, x.dtype)
print('Target:', y.shape, y.dtype)
import torch
print('Shift check:', torch.equal(x[:, 1:], y[:, :-1]))
"`

Expected: Input (2, 256) torch.long, Target (2, 256) torch.long, Shift check: True

---

### Task 12: Structured Comparison Report

- [ ] **Step 1: Collect all metrics**

| Metric | Original (10K) | Expanded (100K) |
|--------|----------------|-----------------|
| Total stories imported | 10,000 | 100,000 |
| Train stories | 9,025 | |
| Valid stories | 485 | |
| Test stories | 490 | |
| Train tokens | 2,007,183 | |
| Valid tokens | 106,069 | |
| Test tokens | 109,071 | |
| Vocabulary size | 4,096 | 4,096 (frozen) |
| Disk usage (encoded) | ~4.4 MB | |
| Train/valid/test proportions | 90/5/5 | |
| Duplicate rejections | N | |
| Empty/malformed rejections | N | |
| Import duration | N | |
| Encoding duration | N | |
| Tokenizer SHA-256 | fddce2e4... | fddce2e4... (same) |
| Validation leakage check | N/A | PASS |
| Test leakage check | N/A | PASS |
| Test suite | 162 passed | |

- [ ] **Step 2: Calculate estimated training duration**

Using pilot02 corrected throughput: 23,347 tokens/sec (full training), 21,514 tokens/sec (end-to-end)

| Target tokens | Updates | Full training time | End-to-end time |
|---------------|---------|-------------------|-----------------|
| 10M | 2,442 | ~7.1 min | ~7.8 min |
| 25M | 6,105 | ~17.8 min | ~19.3 min |
| 50M | 12,210 | ~35.6 min | ~38.7 min |
| 100M | 24,420 | ~71.2 min | ~77.4 min |

- [ ] **Step 3: Record all durations**

- Import duration: ___ seconds
- Encoding duration: ___ seconds

---

### Task 13: Update Documentation and Commit

- [ ] **Step 1: Update PROGRESS.md** with Session 12
- [ ] **Step 2: Update README.md** with expanded dataset usage
- [ ] **Step 3: Update implementation plan** with actual results
- [ ] **Step 4: Commit reviewed source files, tests, documentation**

```bash
git add ned/import_tinystories_subprocess.py ned/import_tinystories.py ned/tokenize.py ned/train.py ned/evaluate.py tests/ PROGRESS.md README.md docs/superpowers/specs/2026-12-17-dataset-expansion-milestone11a.md
git commit -m "feat: Milestone 11A — dataset expansion to 100K TinyStories

- Supervised subprocess import with completion manifest
- Frozen-tokenizer encoding mode
- --data-dir CLI for explicit dataset selection
- --benchmark-dir for external validation evaluation
- 100,000 TinyStories imported, split, encoded with frozen tokenizer
- All 162 existing tests + new regression tests pass

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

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