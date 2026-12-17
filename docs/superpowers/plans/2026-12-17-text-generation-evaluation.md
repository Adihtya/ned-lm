# Text Generation and Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement text generation (sampling) and full validation evaluation for the NED-10M model, enabling quality inspection of the pilot checkpoint before longer training.

**Architecture:** Two new CLI modules (`ned/sample.py` for generation, `ned/evaluate.py` for validation evaluation) that load the trusted `best.pt` checkpoint, verify architecture and tokenizer compatibility, and implement deterministic generation (greedy, temperature, top-k) and token-weighted validation perplexity calculation. Both follow the existing patterns in `ned/train.py` for checkpoint loading, device selection, and fingerprint verification.

**Tech Stack:** PyTorch 2.15.0, Hugging Face Tokenizers 0.23.3, Python 3.12.15, Apple MPS/CPU.

**Spec:** Project handover document (page 15 requirements), existing codebase patterns in `ned/train.py`, `ned/model.py`, `ned/data.py`, `ned/tokenize.py`.

## Global Constraints

- Keep data and weights local. Never upload files or use paid services.
- Use small synthetic fixtures for tests. Stop at the milestone's acceptance check.
- Do not modify the original checkpoint.
- Preserve all existing 140 passing tests.
- Use the existing trained tokenizer (vocab 4096, special IDs: pad=0, bos=1, eos=2, unk=3).
- Context length: 256 tokens. Model: NED-10M (10,101,760 params, 6 blocks, 5 heads, width 320).
- Default generation: max_new_tokens=80, temperature=0.8, top_k=40, seed=42.
- When encoding a generation prompt, follow training BOS convention but do not append terminal EOS.
- Handle literal special-token strings correctly.
- Do not begin the longer training run.

## Review Focus

1. **Checkpoint compatibility mismatch** — loading a checkpoint with different architecture (vocab size, context length, blocks, etc.) must fail fast with clear error.
2. **Tokenizer fingerprint mismatch** — using a different tokenizer than the one used during training must fail fast.
3. **Context cropping during generation** — prompts longer than 256 tokens must be cropped from the left (keep most recent), and position embeddings must be rebuilt correctly for the cropped context.
4. **EOS/PAD/BOS handling during generation** — must never generate PAD (0), must stop at EOS (2), must not generate repeated BOS (1) after the initial one.
5. **Validation target coverage** — evaluation must count every eligible next-token target exactly once across non-overlapping windows including the final short tail.

---

### Task 1: Create `ned/sample.py` — Text Generation Module

**Files:**
- Create: `ned/sample.py`
- Test: `tests/test_sample.py`

**Interfaces:**
- Consumes: `ned.model.NED`, `ned.config.NEDConfig`, `ned.tokenize.load_tokenizer`, `ned.train.select_device`, `ned.train.tokenizer_fingerprint`, `ned.train.dependency_versions`, `ned.train.git_revision`
- Produces: `generate()` function, CLI entry point `main()`

- [ ] **Step 1: Write failing test for greedy decoding reproducibility**

```python
def test_greedy_reproducibility(tmp_data_dir):
    """Same seed produces identical greedy output."""
    # Setup: create minimal model + tokenizer fixture
    # Load checkpoint, generate with seed=42 twice
    # Assert outputs are identical
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sample.py::test_greedy_reproducibility -v`
Expected: FAIL with "module 'ned' has no attribute 'sample'" or "no module named 'ned.sample'"

- [ ] **Step 3: Implement `ned/sample.py` with core generation logic**

Key functions to implement:
- `load_checkpoint(run_dir: Path, device: torch.device) -> dict`: Loads best.pt, verifies model_config, tokenizer fingerprint, dataset hashes
- `encode_prompt(tokenizer, prompt: str, max_context: int) -> torch.Tensor`: Encodes prompt with BOS, no terminal EOS, crops to max_context from left
- `generate_greedy(model, input_ids, max_new_tokens, eos_id) -> list[int]`: Greedy decoding loop with position rebuilding
- `generate_temperature(model, input_ids, max_new_tokens, temperature, top_k, eos_id, seed) -> list[int]`: Temperature + top-k sampling
- `sample_next_token(logits, temperature, top_k, rng) -> int`: Core sampling logic
- `main()`: CLI with args `--run`, `--prompt`, `--max-new-tokens`, `--temperature`, `--top-k`, `--seed`, `--device`

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_sample.py::test_greedy_reproducibility -v`
Expected: PASS

- [ ] **Step 5: Add tests for temperature sampling, top-k bounds, EOS stopping, context cropping, PAD/BOS suppression**

- [ ] **Step 6: Run all sample tests**

Run: `pytest tests/test_sample.py -v`
Expected: All PASS

- [ ] **Step 7: Commit**

```bash
git add ned/sample.py tests/test_sample.py
git commit -m "feat: add ned.sample.py for text generation with greedy/temperature/top-k sampling"
```

---

### Task 2: Create `ned/evaluate.py` — Full Validation Evaluation Module

**Files:**
- Create: `ned/evaluate.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `ned.model.NED`, `ned.config.NEDConfig`, `ned.data.BatchSampler`, `ned.train.select_device`, `ned.train.tokenizer_fingerprint`, `ned.train.dataset_split_hashes`, `ned.train.dependency_versions`, `ned.train.git_revision`
- Produces: `evaluate()` function, CLI entry point `main()`

- [ ] **Step 1: Write failing test for token-weighted loss calculation**

```python
def test_token_weighted_loss(tmp_data_dir):
    """Validation loss equals token-weighted average across windows."""
    # Setup: tiny model + synthetic data
    # Run evaluate on valid split
    # Manually compute expected token-weighted loss
    # Assert match
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_evaluate.py::test_token_weighted_loss -v`
Expected: FAIL with "no module named 'ned.evaluate'"

- [ ] **Step 3: Implement `ned/evaluate.py` with full validation evaluation**

Key functions:
- `load_checkpoint_for_eval(run_dir: Path, device: torch.device) -> tuple[model, config, tokenizer_info]`: Loads best.pt, verifies compatibility
- `compute_full_validation_loss(model, sampler, device) -> tuple[float, int]`: Iterates over ALL validation tokens in non-overlapping windows of context_length, includes final short tail, returns (mean_loss, total_targets)
- `main()`: CLI with args `--run`, `--split` (choices: valid, train), `--device`, `--output`

Output JSON structure:
```json
{
  "split": "valid",
  "checkpoint": "runs/pilot02/best.pt",
  "update": 100,
  "device": "mps",
  "val_loss": 4.855883,
  "perplexity": 128.5,
  "total_targets": 106069,
  "tokenizer_sha256": "fddce2e4d0b03685e96ab685f6e5fc5125dece2318949adb32414e5ad1f5ff66",
  "dataset_split_sha256": "5b0041aadd5b17221587adfc60effe61ccdb4929281a8b0f919b9cf7157df88c",
  "git_revision": "b52f6893a501",
  "dependency_versions": {...}
}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_evaluate.py::test_token_weighted_loss -v`
Expected: PASS

- [ ] **Step 5: Add tests for complete target coverage, final short window, fingerprint mismatch rejection, CPU/MPS support**

- [ ] **Step 6: Run all evaluate tests**

Run: `pytest tests/test_evaluate.py -v`
Expected: All PASS

- [ ] **Step 7: Commit**

```bash
git add ned/evaluate.py tests/test_evaluate.py
git commit -m "feat: add ned.evaluate.py for full validation evaluation with token-weighted perplexity"
```

---

### Task 3: Run Generation Experiment (Part 3 of milestone)

**Files:**
- Modify: `PROGRESS.md` (append results)
- Create: `output/evaluation/` directory for generated examples

- [ ] **Step 1: Run generation for 10 prompts with greedy decoding**

```bash
python -m ned.sample --run runs/pilot02 --prompt "Once upon a time" --max-new-tokens 80 --temperature 0.8 --top-k 40 --seed 42 --device mps
```
... repeat for all 10 prompts

- [ ] **Step 2: Run generation for 10 prompts with temperature sampling (same seeds)**

- [ ] **Step 3: Save all outputs to `output/evaluation/generation_experiment.md`**

- [ ] **Step 4: Run full validation evaluation**

```bash
python -m ned.evaluate --run runs/pilot02 --split valid --device mps
```

- [ ] **Step 5: Record validation loss, perplexity, total targets, generation speed**

- [ ] **Step 6: Update PROGRESS.md with results and observations**

- [ ] **Step 7: Commit**

```bash
git add output/evaluation/ PROGRESS.md
git commit -m "docs: record generation experiment results and validation evaluation"
```

---

### Task 4: Add Regression Tests (Part 4)

**Files:**
- Modify: `tests/test_sample.py`, `tests/test_evaluate.py`

Test coverage for:
- [ ] Context truncation (prompt > 256 tokens)
- [ ] EOS stopping (generation halts at EOS)
- [ ] BOS handling (initial BOS added, no repeated BOS generated)
- [ ] PAD suppression (PAD token never generated)
- [ ] Greedy reproducibility (same seed = same output)
- [ ] Random seed reproducibility (temperature sampling with same seed)
- [ ] Temperature validation (temperature=0 -> greedy, temperature>0 -> stochastic)
- [ ] Top-k bounds (top_k=1 -> greedy, top_k > vocab -> no effect)
- [ ] Checkpoint compatibility (model config mismatch rejected)
- [ ] Tokenizer fingerprint mismatch (different tokenizer rejected)
- [ ] Token-weighted loss calculation
- [ ] Complete validation target coverage (every target exactly once)
- [ ] Final short evaluation window (tail < context_length included)
- [ ] CPU support
- [ ] MPS compatibility where available

- [ ] **Step 1: Add all regression tests**

- [ ] **Step 2: Run complete test suite**

Run: `pytest -q`
Expected: 140+ new tests passing, 0 failures

- [ ] **Step 3: Commit**

```bash
git add tests/test_sample.py tests/test_evaluate.py
git commit -m "test: add regression tests for sample and evaluate modules"
```

---

### Task 5: Final Report and Documentation (Part 5)

**Files:**
- Modify: `PROGRESS.md`, `README.md`

- [ ] **Step 1: Update PROGRESS.md with milestone summary**

Include:
- Files created/modified
- Test commands and exit codes
- Total passing tests
- Actual generated text (all 10 prompts, greedy + temperature)
- Full validation loss and perplexity
- Number of scored tokens
- Generation speed (tokens/sec)
- Observed limitations
- Suggestions for next training experiment
- One beginner-friendly explanation
- One concept question

- [ ] **Step 2: Update README.md with usage instructions for sample and evaluate**

- [ ] **Step 3: Run final verification**

Run: `python -m pytest -q`
Expected: All tests pass

- [ ] **Step 4: Commit**

```bash
git add PROGRESS.md README.md
git commit -m "docs: finalize milestone 10 - text generation and evaluation"
```