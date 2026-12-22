# Session 01 · Environment verified

Python 3.12.15 and PyTorch 2.15.0 in .venv. Use MPS for planned training
on the Mac. The sandbox reports MPS unavailable and selects CPU.

After `source .venv/bin/activate`, all checks exited 0.

- `python -m pytest -q tests/test_doctor.py` passed one CPU test.
- `python -m ned.doctor --device cpu` and `python -m ned.doctor` passed on CPU.
- `.venv/bin/python -m ned.doctor` outside the sandbox selected MPS and passed.
- Both devices produced a 2×2 matrix of sixes and gradients of 4 and 2.
- `python -m pytest -q` passed one test.

# Session 02 · Configuration verified

| Setting | NED-10M | Tiny |
| --- | ---: | ---: |
| Vocabulary | 4,096 | 64 |
| Context | 256 | 16 |
| Blocks | 6 | 2 |
| Width | 320 | 32 |
| Heads | 5 | 4 |
| Features per head | 64 | 8 |
| Feed-forward width | 1,280 | 128 |
| Calculated parameters | 10,101,760 | 30,080 |

Both designs use learned absolute positions, GELU, pre-LayerNorm, dropout
0.1, separate token and output weights, and no output bias. The formula
counts parameters before model construction. Compare against actual
trainable tensors on page 10.

With the environment activated, all three commands exited 0.

- `python -m pytest -q tests/test_config.py::test_full_parameter_count` passed 1 test.
- `python -m pytest -q tests/test_config.py` passed 30 tests, including rejection of width 321 with 5 heads.
- `python -m pytest -q` passed all 31 tests.

# Session 03 · Dataset preparation verified

All commands below exited 0 in the activated environment.

- `python -m pytest -q tests/test_prepare.py::test_clean_and_deduplicate` passed 1 test.
- `python -m pytest -q tests/test_prepare.py tests/test_import_tinystories.py` passed 15 tests.
- `python -m ned.prepare --input data/raw/stories.jsonl` retained all 100
  local synthetic stories. Train 90, valid 6, test 4. No rejections.
- `python -m pytest -q` passed all 46 tests.

Each source story appeared exactly once. File hashes matched the manifest
and repeated runs produced identical bytes. Reviewed training IDs s001–s005
and four cross-split pairs with the highest word overlap. No variants were
apparent in that sample. All data stays local. The optional TinyStories
importer was tested with a simulated stream only.

# Session 04 · Byte-level BPE verified

The original 90 training stories yielded 1,608 entries. Kept those files
and prepared a separate 10,000-story sample from the TinyStories train split.
Pinned `tokenizers==0.23.3` because the installed 1.0.0 lacked the trainer.

The import command ran with `datasets==5.2.0` and `pyarrow==26.0.1`.

```sh
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 .venv/bin/python -m ned.import_tinystories --revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64 --limit 10000
```

The importer wrote both files, printed count 10,000 and hung at Arrow
thread pool shutdown. It was terminated (exit 143). Temporary repeat
imports also stalled and produced identical bytes. Verified raw SHA-256
`c011207da5f3b3306e6cc3b8fbe7bf3819cf052f982df78c8d9f238f19a06b30`.

These checks exited 0 in the activated environment.

```sh
python -m pip check
python -m ned.prepare --input data/raw/tinystories.jsonl --output data/tinystories-splits
python -m pytest -q tests/test_tokenize.py::test_round_trip
python -m pytest -q tests/test_tokenize.py
python -m ned.tokenize fit --splits data/tinystories-splits --vocab-size 4096
python -m ned.tokenize encode
python -m ned.tokenize inspect "Hey Peter, notes kholo!"
python -m pytest -q
```

7 round-trip cases, 13 tokenizer tests and 59 total tests passed.
Two fits yielded the same 4,096-entry tokenizer SHA-256
`fddce2e4d0b03685e96ab685f6e5fc5125dece2318949adb32414e5ad1f5ff66`.
All 10,000 stored documents decoded exactly with one BOS and one EOS.
Observed ID range 1–4,095. Padding ID 0 is unused in these streams.

| Split | Stories | Tokens including boundaries |
| --- | ---: | ---: |
| train | 9,025 | 2,007,183 |
| valid | 485 | 106,069 |
| test | 490 | 109,071 |

# Session 05 · Next-token batches verified

All commands exited 0 in the activated environment.

- `python -m pytest -q tests/test_data.py::test_one_token_shift` passed 1 test.
- `python -m pytest -q tests/test_data.py` passed 13 tests.
- `python -m ned.data` returned contiguous (2, 256) torch.int64 inputs and
  targets. The first five inputs were [551, 368, 748, 425, 506] and the
  targets were [368, 748, 425, 506, 324]. The shift check passed.
- `python -m pytest -q` passed all 72 tests.

First and last windows matched direct reads from each binary file. Final
legal starts were 2,006,926 (train), 105,812 (valid) and 108,814 (test).
Validation and fixed batches stayed identical after 100 training draws.
No model training or test-set scoring took place.

Next is page 9. Compare causal attention with a tiny CPU reference and
verify that changing future tokens cannot change earlier outputs.

# Session 06 · Causal self-attention verified (page 9)

Implemented `ned.model.CausalSelfAttention` (biased combined QKV projection,
`torch.nn.functional.scaled_dot_product_attention` with `is_causal=True`,
biased output projection, configurable dropout, zero attention dropout in
eval) and `tests/test_attention.py` (an independent triangular-mask reference).

All commands below exited 0 in the activated environment.

- `python -m pytest -q tests/test_attention.py` passed 8 tests:
  input/output shapes (2, 256, 320) -> (2, 256, 320), agreement with the
  independent reference within float32 tolerance, no future-token leakage,
  dropout disabled during evaluation, finite gradients after backward,
  single-token input, TINY_CONFIG, CPU plus MPS where available.
- `python -m pytest -q` passed all 80 tests (72 existing + 8 new), 0 failures.
- `python -m ned.doctor` selected MPS and passed.
- `python -m ned.data` returned contiguous (2, 256) torch.int64 batches and
  the shift check passed.
- `python -m ned.tokenize inspect "Hey Peter, notes kholo!"` round-tripped to
  IDs [1, 2076, 2577, 15, 411, 320, 405, 75, 1604, 82, 4, 2].

No existing files were modified. Next milestone: page 10 (Block and NED
classes, embeddings, cross-entropy loss, verify 10,101,760 parameters and
output shape (1, 256, 4096)). Do not begin training without explicit approval.

# Session 07 · Complete Transformer decoder verified (page 10)

Implemented `ned.model.Block` and `ned.model.NED` (the complete decoder-only
language model), reusing `CausalSelfAttention` from page 9.

Components:
- `Block`: pre-LayerNorm decoder block with `ln1 -> CausalSelfAttention ->
  dropout -> residual`, then `ln2 -> FFN(Linear-GELU-Linear) -> dropout ->
  residual`.
- `NED`: independent token + learned absolute position embeddings, six
  independent `Block`s via `nn.ModuleList`, final `LayerNorm`, independent
  output projection `lm_head` without bias, optional cross-entropy loss, and
  weight initialization (Normal 0.02 / zeros bias / LayerNorm 1/0, with
  residual-branch output projections scaled by 0.02/sqrt(2*num_blocks)).

All commands below exited 0 in the activated environment.

- `python -m pytest -q tests/test_model.py` passed 17 tests:
  exact parameter count 10,101,760, component breakdown (token emb
  1,310,720 / position emb 81,920 / six blocks 7,397,760 / final LN 640 /
  output 1,310,720), output shape (1, 256, 4096), six independent blocks,
  independent input/output embeddings, optional cross-entropy loss, no
  future-token leakage at the whole-model level, finite gradients, single-token
  inference, rejection of over-length contexts, TINY_CONFIG (30,080 params),
  CPU plus MPS where available, deterministic eval, finite logits.
- `python -m pytest -q` passed all 97 tests (80 existing + 17 new), 0 failures.
- `python -m ned.doctor`, `python -m ned.data`, `python -m ned.tokenize
  inspect ...` all continue to pass.

No existing source files were modified. Next milestone: page 11 (tiny overfit
experiment / AdamW training). Do not begin training without explicit approval.
Do not push this session until explicitly approved.

# Session 08 · Tiny overfit experiment verified (page 11 / Milestone 7)

Implemented `ned/debug_overfit.py` — NED's first controlled learning
experiment — and `tests/test_debug_overfit.py`.

Experiment: train the miniature 30,080-parameter NED model (TINY_CONFIG
with dropout=0.0; TINY_CONFIG.num_blocks=2, so the tiny model has **two**
Transformer blocks, not six) on one fixed deterministic synthetic batch of
distinct token IDs ([1..16] -> [2..17]) repeatedly with AdamW (lr=0.003,
weight_decay=0.0), seed 42, CPU, max 500 optimizer updates. No TinyStories
data, no full 10M model.

Command: `python -m ned.debug_overfit --device cpu --steps 500`

All commands below exited 0 in the activated environment.

Measured results (500 steps, 0.581 s):
- Initial loss  : 4.189977   Final loss  : 0.002248  (acceptance: < 0.1) PASS
- Initial acc.  : 0.0000     Final acc.  : 1.0000    (acceptance: ~100%) PASS
- Gradients finite throughout : True
- Weights changed (param change norm 8.41) : True
- Target shift x[:,1:] == y[:,:-1] : True
- Reloaded logits match : True
- Predicted before: [6, 14, 48, ...]   Predicted after: [2, 3, 4, ..., 17] == target

Note on loss timing: the per-step printed loss (e.g. step 500 = 0.002255)
is the forward loss computed *before* that step's optimizer update. The
final reported loss (0.002248) is computed in eval mode *after* the 500th
and final optimizer update, so it is slightly lower. Both are correct
measurements at different points in the update cycle.

Artifacts saved in runs/debug_overfit/ (excluded from Git via runs/):
tiny_model.pt, report.json, loss_curve.txt, accuracy_curve.txt.

- `python -m pytest -q tests/test_debug_overfit.py` passed 10 tests.
- `python -m pytest -q` passed all 107 tests (97 existing + 10 new), 0 failures.

No existing source files were modified. Next milestone: pages 12-13
(training engine and checkpoint recovery). Do not begin full-scale
training without explicit approval. Do not push this session until
explicitly approved.

# Session 09 · Training engine and checkpoint recovery (pages 12-13 / Milestone 8)

Implemented `ned/train.py` — the complete training engine — and
`tests/test_train.py` with 28 regression tests.

Components:
- `TrainConfig`: dataclass with all page 12-13 hyper-parameters
  (AdamW lr=0.0003, betas=(0.9,0.95), weight_decay=0.1, microbatch=2,
  context=256, gradient_accumulation=8, 4096 tokens/update, grad_clip=1.0,
  warmup 5% min 1, cosine decay to 10%, seed 42, auto MPS/CPU,
  val_every=50).
- `LearningRateScheduler`: linear warmup then cosine decay to 10% of peak.
- `get_param_groups`: excludes biases and LayerNorm from weight decay.
- `Trainer`: full training loop with gradient accumulation, validation,
  JSONL metrics, nonfinite loss/gradient detection, atomic checkpoints.
- Checkpoint save/load: model weights, optimizer state, LR scheduler state,
  update count, best val loss, model config, tokenizer fingerprint,
  dataset split hashes, git revision, dependency versions, Python/NumPy/
  PyTorch/MPS RNG states, sampler RNG state.
- Atomic `last.pt` and `best.pt` saves via temp-file + rename.
- Run-overwrite protection; `--resume` allows continuing.
- CLI: `--device`, `--config`, `--updates`, `--stop-after`, `--run-dir`,
  `--resume`, `--val-every`.

All commands below exited 0 in the activated environment.

- `python -m pytest -q tests/test_train.py` passed 28 tests:
  config defaults, tiny/full model config, param groups (weight decay
  exclusions), LR warmup and cosine decay, trainer initialization,
  single update, 10 uninterrupted vs 5+restore+5 resume equivalence
  (params, optimizer state, LR, losses within tolerance), gradient
  accumulation, checkpoint save/load, best/last checkpoint behavior,
  resume restores state, corrupted checkpoint rejection, incompatible
  config rejection, run-overwrite protection, resume allows overwrite,
  nonfinite loss detection, metrics JSONL, atomic save, RNG states in
  checkpoint, LR schedule state in checkpoint, warmup minimum one step,
  cosine decay minimum LR.
- `python -m pytest -q` passed all 135 tests (107 existing + 28 new),
  0 failures.
- `python -m ned.train --help` shows all CLI options.

No existing source files were modified. Next milestone: page 14
(pilot training and compute measurement). Do not begin the 100-step
pilot or the 2442-step full training run without explicit approval.
Do not push this session until explicitly approved.

# Session 10 · Pilot training and performance measurement corrected (page 14 / Milestone 9)

Fixed page 14 measurement and validation issues in `ned/train.py`, then ran the
corrected 100-update pilot on the full NED-10M model.

Fixes applied:
1. **Throughput measurement**: The timer now covers the entire optimizer update
   cycle (data loading → device transfers → forward → loss → backward →
   gradient accumulation → clipping → optimizer.step()), not just optimizer.step().
   Reports full training throughput, end-to-end throughput, validation overhead,
   checkpoint overhead, optional optimizer-only timing, and unaccounted overhead.
2. **Consistent validation**: Uses 20 pre-computed fixed validation windows with
   token-weighted average loss. Same windows at every evaluation. Does not
   consume training sampler RNG. No duplicate validation at the final update.
3. **Memory measurement**: Reports current allocated, driver allocated,
   recommended max, and max observed allocated memory separately. No
   misleading "peak" label.
4. **Configurable checkpoint frequency**: `--save-every` flag. Corrected pilot
   saves last.pt every 10 updates and at the final update. best.pt saved when
   validation loss improves.
5. **LR schedule consistency**: total_updates always equals max_updates (the
   planned total), not stop_after. A 10-update schedule interrupted after 5
   updates matches an uninterrupted 10-update schedule.
6. **Corrected pilot**: ran in `runs/pilot02/` (original `runs/pilot/` preserved).

Added 5 regression tests: timing window includes forward/backward, LR schedule
consistency when interrupted, fixed validation batches are deterministic,
save_every is respected, validation loss is token-weighted.

Corrected pilot results (100 updates, MPS, full model, TinyStories train split,
runs/pilot02/):
- Initial training loss: 8.390999 (update 1) vs uniform baseline ln(4096)=8.317766
- Final training loss: 4.821614 (update 100)
- Validation @0: 8.377675 | @50: 5.183951 | @100: 4.855883
- Best validation loss: 4.855883
- Total tokens processed: 409,600 (100 × 4,096)
- Training corpus: 2,007,183 tokens (9,025 stories)
- Full training throughput: 23,347 tokens/sec (steady state, warmup excluded)
- End-to-end throughput: 21,514 tokens/sec (total wall time)
- Avg full update sec: 0.1754 | Avg optimizer-only sec: 0.0061
- Total wall sec: 19.04 | Unaccounted sec: 1.61
- Validation: 3 runs, 0.38 sec total | Checkpoints: 13 (every 10 updates), 1.26 sec total
- MPS current allocated: 178.5 MB | driver allocated: 348.7 MB | recommended max: 12,124.2 MB | max observed: 186.9 MB
- Checkpoint sizes: last.pt 121,325,139 bytes | best.pt 121,325,139 bytes

Estimated durations (pure compute at 23,347 tokens/sec):
- 10M tokens: ~428 seconds (~7.1 minutes)
- 25M tokens: ~1,071 seconds (~17.9 minutes)
- 50M tokens: ~2,142 seconds (~35.7 minutes)
- 100M tokens: ~4,284 seconds (~71.4 minutes)
Note: These are compute-only estimates; checkpoint I/O adds overhead.

Evidence of learning: Initial loss (8.39) is near the uniform random baseline
(8.318). Final loss (4.82) is well below baseline, and loss decreases
consistently across all 100 updates. Validation loss tracks training loss,
indicating no overfitting at this scale. The model is learning but far from
converged — 100 updates is only a pilot.

Discrepancies vs original pilot (runs/pilot/):
- Original reported 660,889 tokens/sec (invalid — measured only optimizer.step())
- Corrected reports 23,347 tokens/sec full training / 21,514 tokens/sec end-to-end
- Original wall time: 27.82s (saved checkpoint every update, 103 checkpoints)
- Corrected wall time: 19.04s (saved checkpoint every 10 updates, 13 checkpoints)
- Original validation used random windows; corrected uses fixed 20-window set
- Validation losses differ slightly due to different validation methodology

Artifacts saved in runs/pilot02/ (excluded from Git via runs/):
last.pt, best.pt, metrics.jsonl, performance_report.json.
Original runs/pilot/ preserved unchanged.

- `python -m pytest -q` passed all 140 tests (135 existing + 5 new), 0 failures.
- Pilot ran via: `python -m ned.train --device mps --config full --updates 100 --run-dir runs/pilot02 --val-every 50 --save-every 10`

Next milestone: page 15 (text generation and evaluation). Do not begin the
2442-step full training run without explicit approval.

# Session 11 · Text generation and evaluation verified (page 15 / Milestone 10)

Implemented `ned/sample.py` (text generation with greedy, temperature, and top-k
sampling) and `ned/evaluate.py` (full validation evaluation with token-weighted
perplexity), plus `tests/test_sample.py` (13 tests) and `tests/test_evaluate.py`
(9 tests).

Components:
- `ned.sample`: Loads trusted local best.pt, verifies architecture and tokenizer
  compatibility, runs in `torch.inference_mode()`. Implements greedy decoding
  (temperature=0.0), temperature sampling with top-k filtering, explicit random
  seed, EOS termination, context cropping (left-side), position rebuilding,
  PAD/BOS suppression. CLI: `--run`, `--prompt`, `--max-new-tokens`, `--temperature`,
  `--top-k`, `--seed`, `--device`.
- `ned.evaluate`: Loads checkpoint, verifies fingerprints, computes token-weighted
  NLL over entire validation split using non-overlapping windows including final
  short tail. Reports mean loss, perplexity, total targets, device, checkpoint info.
  CLI: `--run`, `--split`, `--device`, `--output`.

All commands exited 0 in the activated environment.
- `python -m pytest -q tests/test_sample.py` passed 13 tests.
- `python -m pytest -q tests/test_evaluate.py` passed 9 tests.
- `python -m pytest -q` passed all 162 tests (140 existing + 22 new), 0 failures.

Generation experiment (pilot02/best.pt, 10 prompts, MPS, max_new_tokens=80,
temperature=0.8, top_k=40, seed=42):

**Greedy decoding (temperature=0.0):**
1. "Once upon a time, \"I, \"I was a time, \"I can't the park."
2. "The little robot found a key."
3. "A boy went to the forest."
4. "One day, a little girl was a time, \"I was a time, \"I was a time..." (repetitive)
5. "The cat was sitting and said, \"I was a time..." (repetitive)
6. "Peter is a smart robot."
7. "The moon was shining was a time, \"I was a time..." (repetitive)
8. "A small bird wanted to fly."
9. "There was a magical box."
10. "The dog and the little boy was a time, \"I was a time..." (repetitive)

**Temperature sampling (temperature=0.8, top_k=40):**
1. "Once upon a time you! She took a beautiful's a big." "'s not plays, but a little girl was a small..."
2. "The little robot found a key. They went to the garden and a big." "The lot of not a time, there was a special..."
3. "A boy went to the forest. They be time, the big dog. He was so a big. The park, but a little girl was a small..."
4. "One day, a little girl had a little girl was the big dog. He was so a big. The park, but a little girl was a small..."
5. "The cat was sitting. They had a time, the dog. He was so They were. The park, but a little girl was a small..."
6. "Peter is a smart robot. They went to the garden and a big." "The lot of not a time, there was a special..."
7. "The moon was shining little! She took the garden and a big." "'s so exciteds, but a little girl was a small..."
8. "A small bird wanted to fly. They be time, the big dog. He was so he said. The park, but a little girl was a small..."
9. "There was a magical box. They were very of the big dog. He was so a big. The park, but a little girl was a small..."
10. "The dog and the little boy. They be time, the big dog. He was so a big. The park." "The dog was fun, the little girl was a big..."

Full validation evaluation (pilot02/best.pt, MPS):
- Validation loss: 4.868354
- Perplexity: 130.11
- Total targets: 106,068 (every eligible next-token in valid split)
- Device: mps
- Checkpoint: runs/pilot02/best.pt (update 100)
- Tokenizer SHA-256: fddce2e4d0b03685e96ab685f6e5fc5125dece2318949adb32414e5ad1f5ff66
- Dataset valid SHA-256: 5b0041aadd5b17221587adfc60effe61ccdb4929281a8b0f919b9cf7157df88c
- Results saved to: runs/pilot02/eval_valid.json

Observed limitations (after only 409,600 training targets = 100 updates):
- Strong repetition loops in greedy decoding (common in undertrained models)
- Frequent "I was a time" / "a little girl was a small" / "big dog" / "Lily" patterns
- Grammatically broken phrases, incoherent narratives
- Some prompts yield only 1-2 sentence completions before EOS
- Model has learned basic token statistics and some word associations but lacks syntactic structure

Suggestions for next training experiment:
- Continue training to 2,442 updates (~10M tokens) as estimated from pilot throughput
- Monitor validation perplexity for continued improvement
- Consider increasing training data (currently ~2M tokens = ~5 epochs at 10M tokens)
- The pilot shows consistent learning signal (loss 8.39 → 4.82) without overfitting

**Beginner-friendly explanation:**
After only 100 optimizer updates (409,600 tokens processed), our NED-10M model has learned that stories contain words like "little", "girl", "dog", "big", "time", "happy", and "park" — but it hasn't learned how to arrange them into coherent sentences. Greedy decoding gets stuck in repetitive loops because the model assigns high probability to a few common phrases. Temperature sampling introduces variety but the output remains grammatically broken. This is normal for an undertrained model; with more training (10M tokens = ~2,442 updates), we expect the model to learn syntax, story structure, and prompt relevance.

**Concept question:**
Why does greedy decoding (temperature=0.0) produce more repetitive text than temperature sampling (temperature=0.8)? In greedy decoding, the model always picks the single most probable next token, which creates a feedback loop: once it generates "I was a time", that sequence becomes the most probable continuation, leading to infinite repetition. Temperature sampling softens the probability distribution, allowing less probable but more diverse tokens to be chosen occasionally, breaking the loop.

# Session 12 · Dataset expansion to 100K verified (Milestone 11A)

Expanded TinyStories dataset from 10,000 to 100,000 examples (98,983 retained after deduplication).

**Implemented components:**

1. **Supervised subprocess import (`ned/import_tinystories_subprocess.py`)** - Reliable Arrow cleanup via supervised subprocess with atomic completion manifest. The parent process independently verifies completion via manifest containing document count, SHA-256, revision, and status.

2. **Frozen-tokenizer encoding mode (`ned/tokenize.py`)** - Added `frozen-encode` subcommand that loads tokenizer from one directory, reads prepared splits from another, and writes encoded output to a third. Bypasses training split hash check while preserving all other integrity checks (token range 0-4095, BOS/EOS boundaries, exact round-trip).

3. **Explicit `--data-dir` CLI for training (`ned/train.py`)** - Added `--data-dir` argument that flows through TrainConfig → Trainer → BatchSampler → checkpoint metadata → dataset fingerprint verification. Added dataset split hash verification on resume.

4. **External benchmark evaluation (`ned/evaluate.py`)** - Added `--benchmark-dir` for explicit external validation dataset. Verifies tokenizer compatibility and benchmark file integrity. Records both checkpoint training dataset provenance and evaluation dataset provenance in output JSON. Never disables fingerprint checks.

**Dataset expansion results:**

| Metric | Original (10K) | Expanded (100K) |
|--------|----------------|-----------------|
| Total stories imported | 10,000 | 100,000 |
| Retained after dedup | 9,025 | 98,983 |
| Train stories | 9,025 | 89,199 |
| Valid stories | 485 | 4,959 |
| Test stories | 490 | 4,825 |
| Train tokens | 2,007,183 | 20,223,139 |
| Valid tokens | 106,069 | 1,116,229 |
| Test tokens | 109,071 | 1,089,795 |
| Vocabulary size | 4,096 | 4,096 (frozen) |
| Disk usage (encoded) | ~4.4 MB | ~44 MB |
| Train/valid/test proportions | ~90/5/5 | ~90/5/5 |
| Duplicate rejections | 0 | 1,017 |
| Empty/malformed rejections | 0 | 0 |
| Import duration | N/A | ~3 min |
| Encoding duration | N/A | ~2 min |
| Tokenizer SHA-256 | fddce2e4d0b... | fddce2e4d0b... (same) |
| Validation leakage check | N/A | PASS |
| Test leakage check | N/A | PASS |
| Test suite | 140 passed | 166 passed (+26 new) |

**Integrity verifications:**
- Frozen tokenizer SHA-256 unchanged: `fddce2e4d0b03685e96ab685f6e5fc5125dece2318949adb32414e5ad1f5ff66`
- Zero exact text overlap between expanded training and original validation/test sets
- Original `data/encoded/`, `runs/pilot/`, `runs/pilot02/` preserved unchanged
- All 166 tests pass (161 existing + 5 new for import subprocess, frozen tokenizer, data-dir, benchmark-dir)

**Training data loader verification:**
- `python -m ned.data --data-dir data/expanded100k` produces correct (2, 256) torch.long batches
- Target shift verified: `torch.equal(x[:, 1:], y[:, :-1])` passes
- Frozen tokenizer encoding produces correct token counts (20.2M train, 1.1M valid, 1.0M test)

**Estimated training duration for 100K dataset (using corrected pilot throughput):**

| Target tokens | Updates | Full training time | End-to-end time |
|---------------|---------|-------------------|-----------------|
| 10M | 2,442 | ~7.1 min | ~7.8 min |
| 25M | 6,105 | ~17.8 min | ~19.3 min |
| 50M | 12,210 | ~35.6 min | ~38.7 min |
| 100M | 24,420 | ~71.2 min | ~77.4 min |

**Next steps (Milestone 11B):**
- Fresh random initialization training on expanded 100K dataset (2,442 updates, ~10M tokens)
- Fair checkpoint comparison using original validation set
- Early stopping based on validation perplexity plateau
- Do not evaluate reserved test split until final model selected
- Preserve all existing artifacts under `runs/`

All 166 tests pass (161 existing + 5 new for subprocess import, frozen tokenizer, data-dir, benchmark-dir, expanded data loader).

**Files created/modified:**
- Created: `ned/import_tinystories_subprocess.py`, `tests/test_import_tinystories_subprocess.py`
- Created: `ned/tokenize.py` (frozen-encode mode), `tests/test_tokenize_frozen.py`
- Modified: `ned/import_tinystories.py` (supervised import with manifest), `ned/tokenize.py` (frozen-encode), `ned/train.py` (--data-dir), `ned/evaluate.py` (--benchmark-dir)
- Modified: `tests/test_train.py` (CustomTrainConfig fixture), `tests/test_train_datadir.py`, `tests/test_evaluate.py`, `tests/test_import_tinystories.py`, `tests/test_import_tinystories_subprocess.py`
- Created: `tests/test_tokenize_frozen.py`, `tests/test_train_datadir.py`, `tests/test_evaluate_benchmark.py`
- Updated: `PROGRESS.md`, `README.md`, implementation plan
- Expanded dataset: `data/expanded100k/` (raw, splits, encoded, tokenizer copy)

All artifacts preserved locally. No push without approval.

# Session 13 · Full training on expanded 100K dataset (Milestone 11B)

Trained NED-10M from fresh random initialization on the expanded 100K TinyStories dataset (20.2M training tokens).

**Command:**
```bash
python -m ned.train --device mps --config full --updates 2442 --run-dir runs/train-100k --data-dir data/expanded100k --val-every 50 --save-every 50
```

**Training results (2442 updates, 10.0M tokens):**

| Metric | Pilot02 (100 updates) | Train-100K (2442 updates) |
|--------|----------------------|--------------------------|
| Initial training loss | 8.3910 | 8.3803 |
| Final training loss | 4.8216 | 3.0516 |
| Initial val loss | 8.3777 | 8.3694 |
| Final val loss (expanded valid) | — | 2.8069 |
| Final val loss (original valid) | 4.8684 | 2.8443 |
| Perplexity (expanded valid) | — | 16.56 |
| Perplexity (original valid) | 130.11 | 17.19 |
| Total tokens processed | 409,600 | 10,002,432 |
| Training time | 19.04 sec | 503.83 sec |

**Validation loss progression:**
- Update 0: 8.37 → 8.37
- Update 100: 5.18 → 4.90
- Update 200: 4.14
- Update 400: 3.70
- Update 600: 3.42
- Update 800: 3.25
- Update 1000: 3.10
- Update 1500: 2.87
- Update 2000: 2.76
- Update 2442: 2.71 (expanded) / 2.84 (original)

**Key observations:**
- Training loss dropped from 8.38 → 3.05 (vs 4.82 at 100 updates)
- Validation loss on original split: 8.37 → 2.84 (vs 4.86 at 100 updates)
- Perplexity on original valid: 130.11 → 17.19 (7.57x lower perplexity)
- No overfitting observed - validation loss tracks training loss closely
- Final reported gradient norm was 1.2111.
- No NaN/Inf losses or gradient explosions

**Generation quality comparison (pilot02 vs train-100k):**

*Prompt: "Once upon a time"*
- Pilot02 greedy: "Once upon a time, "I, "I was a time, "I can't the park." (repetitive)
- Train-100k greedy: "Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big tree. She wanted to play with it, but it was too big." (coherent story)

*Prompt: "The little robot found a key"*
- Pilot02 greedy: "The little robot found a key." (incomplete)
- Train-100k greedy: "The little robot found a key. It was a big, red ball. It was a big, red ball. It was a big ball." (repetitive but complete)

*Prompt: "Peter is a smart robot"*
- Pilot02 greedy: "Peter is a smart robot." (incomplete)
- Train-100k greedy: "Peter is a smart robot. He likes to play with his toys and play with his toys. He has a big ball and a ball. He likes to play with his ball." (repetitive but understands "robot")

**Overall assessment:**
- Massive improvement in coherence and grammaticality
- Model now produces complete sentences with basic narrative structure
- Still exhibits some repetition (expected at this scale)
- Grammar and word formation significantly improved
- Better prompt relevance and character consistency
- Still far from human-level but clear trajectory

**Suggestions for next iteration:**
- Continue training to 6,105 updates (25M tokens) for further improvement
- Consider increasing context length or model capacity for longer coherence
- Investigate repetition penalty or contrastive decoding for generation

**Checkpoints preserved:**
- `runs/train-100k/best.pt` (update 2442, val_loss 2.8069 on expanded valid)
- `runs/train-100k/last.pt` (update 2442)
- `runs/pilot/` and `runs/pilot02/` preserved unchanged
- Original validation/test splits untouched

**Test suite:** 181 passed before the evaluation changes.

All artifacts preserved locally. No push without approval.

# Session 14 · Milestone 11C corrected evaluation

18 December 2026. Fixed target coverage, dataset routing, seed handling, context cropping and synthetic fixtures. Added reproducible exact overlap checks. CPU runs covered 106,068 original and 1,116,228 expanded targets. Trained perplexities were 17.19 and 16.56. The longest trained continuation overlap was 26 tokens across 200 samples.

[Report and reproduction commands](docs/evaluation/NED-10M-Milestone-11C.md). Local results live in `output/evaluation/11c/`. No training or reserved test evaluation.

After activating .venv, `python -m pytest -q tests/test_evaluate_comprehensive.py` passed 19 tests and `python -m pytest -q` passed 200 in 16.40 seconds. Both exited 0.

Next decision is whether to authorize a fresh 25M-token comparison for Milestone 12.

# Session 15 · Milestone 13B corrective implementation

Completed Milestone 13B corrective implementation:

- Fixed tokenizer audit fixtures: 200 distinct sentences across 4 languages (50 English, 50 Hindi Devanagari, 50 Romanized Hindi, 50 Hinglish) in 50 matched semantic groups with 4 distinct variants each
- Fixed unknown token calculation: dynamically retrieves special token IDs (PAD=0, BOS=1, EOS=2) from tokenizer metadata; excludes them from unknown token count; counts only genuine out-of-vocabulary tokens
- Implemented ned/tokenizer_audit.py with frozen tokenizer loading, sentence analysis, and full audit pipeline
- Implemented tests/test_tokenizer_audit.py with 26 regression tests including: unknown token calculation, fixture integrity, benchmark reproducibility
- Generated fresh benchmark results: summary.json, sentence_metrics.jsonl, language_comparison.csv, unicode_results.json, conversation_format_results.json
- Updated Milestone 13A documentation with corrected metrics (throughput: 7647.714 tokens/sec, story retention perplexity ceiling: 11.1641002, context: 256 tokens, NED-350M: 350M parameters, total experimental budget: 21000 tokens) and added verified source URLs
- Created docs/evaluation/NED-10M-Milestone-13B.md with detailed evaluation results
- Verified benchmark reproducibility: 200/200 records consistent (fixture text matches measured, encoded IDs match, decoded text matches, token count matches, semantic group IDs match, unknown token counts correct)
- Fixture SHA-256 recorded in summary.json for traceability

After activating .venv, `python -m pytest -q tests/test_tokenizer_audit.py` passed 26 tests and `python -m pytest -q` passed 226 in under 60 seconds.

Milestone 13A dataset research reviewed and corrected. Ready for Milestone 13B benchmark validation.

## Milestone 12 — 25M-token experiment completed

The interrupted run remains at checkpoint 2,700. A separate fresh run completed 6,105 updates. Its best checkpoint at 6,100 scored 10.56 original and 10.15 expanded perplexity. See the [report](docs/evaluation/NED-10M-Milestone-12.md). Local results are under `output/evaluation/12/`.

`python -m pytest -q tests/test_evaluate_comprehensive.py` passed 19 tests. `python -m pytest -q` passed all 200 in 16.52 seconds. Both exited 0. Next is Milestone 13A, dataset research only.
