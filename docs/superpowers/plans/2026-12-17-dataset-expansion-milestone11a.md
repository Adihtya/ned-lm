# Milestone 11A — Dataset Expansion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expand training data from 10,000 to 100,000 TinyStories examples, then run a longer training experiment (2,442 updates, 10M tokens) to improve NED's language generation quality.

**Architecture:** Stream 100,000 examples from Hugging Face TinyStories dataset, prepare splits with same hash-based methodology, encode with existing frozen tokenizer (vocab 4096), train fresh NED-10M model from random initialization, compare checkpoints against pilot02 baseline.

**Tech Stack:** PyTorch 2.15.0, Hugging Face Tokenizers 0.23.3, Python 3.12.15, datasets library, Apple MPS/CPU.

**Spec:** Project handover document, existing codebase patterns in `ned/prepare.py`, `ned/import_tinystories.py`, `ned/tokenize.py`, `ned/train.py`.

## Global Constraints

- Keep data and weights local. Never upload files or use paid services.
- Preserve existing `runs/pilot/` and `runs/pilot02/` directories unchanged.
- Do not modify model architecture.
- Do not retrain tokenizer (keep existing 4096-entry tokenizer).
- Do not evaluate reserved test split.
- Preserve existing training/validation artifacts.
- Safe streaming import to avoid Arrow shutdown stall.
- Prevent duplicate and cross-split data leakage.
- Same hash-based split methodology as before.

---

## 1. Existing Dataset and Tokenizer Compatibility

**Current state (verified):**
- Tokenizer: 4096 vocab, SHA-256 `fddce2e4d0b03685e96ab685f6e5fc5125dece2318949adb32414e5ad1f5ff66`
- Encoded splits in `data/encoded/` using tokenizer trained on 10,000 examples
- Train: 2,007,183 tokens (9,025 stories)
- Valid: 106,069 tokens (485 stories)  
- Test: 109,071 tokens (490 stories)

**Plan:** Use **same tokenizer** (frozen) for expanded dataset. Tokenizer was trained on 10,000 examples which is sufficient for 4096 vocab. The expanded data will be encoded with this frozen tokenizer.

- [ ] Verify tokenizer covers expanded vocabulary (should, since byte-level BPE + 4 special tokens covers all UTF-8)
- [ ] Do NOT re-run `ned.tokenize fit` — keep existing tokenizer

---

## 2. Expected Dataset Size and Disk Requirements

**Estimates from 10K sample:**
- 10,000 stories → 2,222,323 total encoded tokens
- Train: 2,007,183 tokens (9,025 stories) ≈ 222 tokens/story
- Valid: 106,069 tokens (485 stories) ≈ 219 tokens/story
- Test: 109,071 tokens (490 stories) ≈ 223 tokens/story

**Projected for 100K (10x):**
- Total encoded tokens: ~22.2M tokens
- Train: ~20M tokens (90,000 stories) → ~40 MB .bin file
- Valid: ~1M tokens (5,000 stories) → ~2 MB .bin file
- Test: ~1M tokens (5,000 stories) → ~2 MB .bin file
- Raw JSONL: ~50-100 MB (compressed)

**Disk requirements:** ~100-200 MB additional (well within 16 GB limit)

---

## 3. Safe Streaming Import of 100,000 Examples

**Previous issue:** Apache Arrow thread pool shutdown hang after successful write.

**Solution:** Use `datasets` streaming mode with explicit cleanup.

```bash
# Import with streaming and explicit limit
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 \
python -m ned.import_tinystories --revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64 --limit 100000
```

**Code changes needed in `ned/import_tinystories.py`:**
- [ ] Add `--stream` flag to use `streaming=True` in `load_dataset`
- [ ] Add explicit `del dataset` and `gc.collect()` after write
- [ ] Add timeout handling for Arrow cleanup
- [ ] Write directly to `data/raw/tinystories-100k.jsonl` (separate file)
- [ ] Record source metadata in `data/raw/tinystories-100k.source.json`

---

## 4. Resolution of Arrow Shutdown Stall

**Root cause:** PyArrow thread pool doesn't shut down cleanly after streaming.

**Mitigations:**
1. Use `streaming=True` with explicit iteration (not `to_pandas()`)
2. Call `import pyarrow as pa; pa.shutdown()` after write
3. Run import in subprocess with timeout, kill if hangs
4. Verify output file integrity (line count, hash) after forced termination

**Implementation:**
```python
# In import_tinystories.py
import pyarrow as pa
try:
    # streaming import
    for example in dataset:
        f.write(json.dumps(example) + "\n")
finally:
    pa.shutdown()  # Force Arrow cleanup
```

---

## 5. Preservation of Existing Training and Validation Artifacts

**Existing artifacts (DO NOT MODIFY):**
- `runs/pilot/` — original pilot (103 checkpoints, preserved)
- `runs/pilot02/` — corrected pilot (13 checkpoints, preserved)
- `data/encoded/` — current 10K encoded splits
- `data/tokenizer.json` / `tokenizer.meta.json` — frozen tokenizer

**New artifacts will be created in separate locations:**
- `data/raw/tinystories-100k.jsonl` — new raw import
- `data/tinystories-100k-splits/` — new prepared splits
- `data/encoded-100k/` — new encoded splits (separate directory)
- `runs/train-100k/` — new training run directory

---

## 6. Prevention of Duplicate and Cross-Split Data Leakage

**Current methodology (preserve exactly):**
- Hash-based split: SHA-256(text) % 100 → bucket
- 0-89: train, 90-94: valid, 95-99: test
- Exact duplicate detection by text hash
- `group_id` support for labeled variants

**Implementation:** Use same `ned.prepare.py` with new `--input` pointing to 100K file and new `--output` directory. The hash-based split guarantees:
- Same text → same split (deterministic)
- No cross-split contamination
- Existing validation set unchanged (different input file)

---

## 7. Preservation of Original Validation Benchmark

**Critical:** The existing validation set (`data/encoded/valid.bin`) must remain unchanged for fair comparison.

**Strategy:** 
- New validation set in `data/encoded-100k/valid.bin` (from 100K data)
- Keep `data/encoded/valid.bin` for evaluating both old and new models
- When comparing models, evaluate BOTH on the ORIGINAL validation set
- This ensures apples-to-apples perplexity comparison

---

## 8. Keeping Existing 4096-Entry Tokenizer Unchanged

**Tokenizer:** Frozen at `data/tokenizer.json` (SHA-256 `fddce2e4d0b03685e96ab685f6e5fc5125dece2318949adb32414e5ad1f5ff66`)

**Encoding new data:**
```bash
# Use existing tokenizer to encode expanded splits
python -m ned.tokenize --data-dir data-100k encode
```

Where `data-100k/` contains symlinks or copies of:
- `data-100k/tokenizer.json` → `data/tokenizer.json`
- `data-100k/tokenizer.meta.json` → `data/tokenizer.meta.json`
- `data-100k/tinystories-100k-splits/` → new prepared splits

---

## 9. Encoding Expanded Data into Separate Local Directory

**Directory structure:**
```
data/
├── encoded/                    # 10K data (PRESERVED)
├── encoded-100k/               # NEW - 100K encoded data
│   ├── train.bin
│   ├── valid.bin
│   ├── test.bin
│   └── manifest.json
├── tinystories-100k-splits/    # NEW - prepared splits
│   ├── train.jsonl
│   ├── valid.jsonl
│   ├── test.jsonl
│   └── manifest.json
└── tokenizer.json              # SHARED (frozen)
```

**Commands:**
```bash
# Prepare splits in new directory
python -m ned.prepare --input data/raw/tinystories-100k.jsonl --output data/tinystories-100k-splits

# Encode with frozen tokenizer (symlink tokenizer files)
mkdir -p data-100k
ln -s ../data/tokenizer.json data-100k/tokenizer.json
ln -s ../data/tokenizer.meta.json data-100k/tokenizer.meta.json
ln -s ../data/tinystories-100k-splits data-100k/splits
python -m ned.tokenize --data-dir data-100k encode
# Output goes to data-100k/encoded/
mv data-100k/encoded data/encoded-100k
```

---

## 10. Training: Fresh Initialization vs Continuing from Pilot

**Decision: Train from FRESH random initialization**

**Rationale:**
- Pilot02 only 100 updates (409,600 tokens) — severely undertrained
- Fresh initialization with 100K data = clean baseline
- Can compare: fresh 100K vs pilot02 (10K) vs fresh 10K (if run)
- Avoids any potential bias from pilot checkpoint

**If continuing from pilot were desired:**
- Would need to extend LR schedule (total_updates=2442)
- But pilot only saw 10K data — continuing would mix data distributions

**Implementation:** New training run with `--config full --updates 2442 --run-dir runs/train-100k`

---

## 11. Fair Checkpoint Comparison Strategy

**Comparison matrix:**
| Model | Data | Updates | Tokens | Eval on |
|-------|------|---------|--------|---------|
| pilot02 | 10K | 100 | 409,600 | orig valid |
| fresh-10K | 10K | 2,442 | 10M | orig valid |
| fresh-100K | 100K | 2,442 | 10M | orig valid |

**Metrics to compare:**
- Validation loss / perplexity on ORIGINAL validation set
- Generation quality (same 10 prompts, same seeds)
- Training loss curves
- Throughput (should be similar)

**Implementation:**
```bash
# Evaluate all checkpoints on original validation set
python -m ned.evaluate --run runs/pilot02 --split valid --device mps
python -m ned.evaluate --run runs/train-100k --split valid --device mps
# Note: need to symlink original valid.bin for fresh runs
```

---

## 12. Estimated Memory Consumption and Training Duration

**From pilot02 (corrected):**
- MPS max observed: 186.9 MB
- Full training throughput: 23,347 tokens/sec
- End-to-end: 21,514 tokens/sec
- Total wall time for 100 updates: 19.04 sec

**Projected for 2,442 updates:**
- Tokens: 2,442 × 4,096 = 10,002,432 tokens
- Compute time: 10,002,432 / 23,347 ≈ 428 sec (7.1 min)
- End-to-end: 10,002,432 / 21,514 ≈ 465 sec (7.8 min)
- Checkpoint overhead: 2442/10 × 0.097 ≈ 23.7 sec
- Validation: 2442/50 × 0.13 ≈ 6.3 sec
- **Total estimated: ~8-9 minutes wall time**

**Memory:** Same model → same peak ~187 MB MPS (well within 16 GB)

---

## 13. Recommended Checkpoint Frequency

**Pilot02 used:** `--save-every 10` (13 checkpoints for 100 updates)

**For 2,442 updates:**
- `--save-every 50` → ~49 checkpoints (reasonable)
- `--save-every 100` → ~25 checkpoints (minimal)
- Best checkpoint saved when validation improves

**Recommendation:** `--save-every 50` (balances recovery granularity with disk I/O)

---

## 14. Validation and Early Stopping Strategy

**Validation schedule:** `--val-every 50` (same as pilot)
- 2,442 / 50 = ~49 validation runs
- Plus initial (update 0) and final = ~51 validations

**Early stopping criteria (manual, not automatic):**
- Monitor validation loss in `metrics.jsonl`
- Stop if no improvement for 200+ updates (4 validations)
- Current pilot: loss dropped 8.39 → 4.82 over 100 updates
- Expect continued improvement but diminishing returns

**Validation methodology:** Use original validation set for ALL models
```bash
# For fresh-100k run, symlink original validation for fair eval
ln -s ../data/encoded/valid.bin runs/train-100k/valid.bin
# Or modify evaluate.py to accept explicit validation file
```

---

## Complete Task Breakdown

### Phase 1: Import and Prepare (Tasks 1-4)

- [ ] **Task 1:** Modify `ned/import_tinystories.py` for safe streaming import
  - Add `--stream` flag, explicit cleanup, timeout handling
  - Output to `data/raw/tinystories-100k.jsonl`
  - [ ] Test with 1,000 examples first
  - [ ] Run full 100,000 import
  - [ ] Verify line count and hash

- [ ] **Task 2:** Prepare splits for 100K data
  - `python -m ned.prepare --input data/raw/tinystories-100k.jsonl --output data/tinystories-100k-splits`
  - [ ] Verify split counts and hashes
  - [ ] Verify no overlap with original 10K splits

- [ ] **Task 3:** Encode with frozen tokenizer
  - Create `data-100k/` with symlinks
  - `python -m ned.tokenize --data-dir data-100k encode`
  - [ ] Move output to `data/encoded-100k/`
  - [ ] Verify token counts and round-trip

- [ ] **Task 4:** Verify data integrity
  - [ ] No duplicate stories across splits
  - [ ] No cross-contamination with original 10K data
  - [ ] Tokenizer round-trip works
  - [ ] Special token IDs correct

### Phase 2: Training (Task 5)

- [ ] **Task 5:** Run 2,442-update training on 100K data
  - `python -m ned.train --device mps --config full --updates 2442 --run-dir runs/train-100k --val-every 50 --save-every 50`
  - [ ] Monitor training loss progression
  - [ ] Monitor validation loss (on ORIGINAL valid set)
  - [ ] Check for early stopping signals

### Phase 3: Evaluation and Comparison (Tasks 6-7)

- [ ] **Task 6:** Evaluate fresh-100k on original validation set
  - `python -m ned.evaluate --run runs/train-100k --split valid --device mps`
  - [ ] Compare perplexity with pilot02

- [ ] **Task 7:** Generation experiment with fresh-100k
  - Same 10 prompts, same seeds, both greedy and temperature
  - [ ] Compare with pilot02 outputs
  - [ ] Document improvements/regressions

### Phase 4: Documentation (Task 8)

- [ ] **Task 8:** Update PROGRESS.md and README.md
  - [ ] Record all metrics
  - [ ] Document comparison results
  - [ ] Commit all reviewed files

---

## Risk Assessment and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Arrow shutdown stall | High | Medium | Subprocess with timeout, explicit `pa.shutdown()` |
| OOM on MPS | Low | High | Model same size, pilot used 187 MB max |
| Validation overfitting | Medium | High | Evaluate on ORIGINAL valid set, monitor gap |
| Data leakage | Low | High | Hash-based splits, verify no overlap |
| Tokenizer OOV | Low | Medium | Byte-level BPE covers all UTF-8 |
| Training instability | Low | Medium | Same hyperparams as pilot, seed 42 |

---

## Approval Required

This plan requires your approval before proceeding. Key decisions needing confirmation:

1. **Fresh initialization vs continue from pilot** — Plan assumes fresh. Confirm?
2. **Checkpoint frequency** — `--save-every 50` OK?
3. **Validation on original set** — Symlink approach OK?
4. **Early stopping** — Manual monitoring, not automatic?
5. **Test split** — Will NOT be evaluated (per instructions)?
6. **Tokenizer** — Frozen, no retraining (confirmed)?
7. **Model architecture** — Unchanged (confirmed)?

**Estimated total wall time:** ~15-20 minutes (import + prepare + encode + train + evaluate)

Please review and approve before I begin implementation.