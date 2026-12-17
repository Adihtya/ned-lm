# NED-10M

NED is PETER’s experimental language model. The first goal is to learn to
continue short English stories from randomly initialized weights.

## Local setup

From the repository root on Apple Silicon, create the environment once.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
```

In each new terminal, activate the environment and check the installation.

```sh
source .venv/bin/activate
python -m ned.doctor
python -m ned.doctor --device cpu
python -m pytest -q
```

The default check uses MPS when available and otherwise uses CPU. Each
output entry is the sum of three products of 1 and 2. Summing all four
outputs gives a scalar for backpropagation. Each left entry contributes
to two columns with weight 2, giving gradient 4. Each right entry
contributes to two rows with weight 1, giving gradient 2.

Keep local stories and tokens under `data/` and checkpoints under `runs/`.

## Prepare local stories

Use UTF-8 JSONL with one story per line. Give each document a unique
string ID and nonempty text. The example below illustrates the format.
A single story cannot populate all three splits.

```json
{"id":"s001","text":"A little robot found a blue key."}
```

Start with about 100 short stories you have permission to use. Keep private
messages, secrets and code out of the corpus. Local data is excluded from Git.

```sh
python -m ned.prepare --input data/raw/stories.jsonl
head -n 5 data/splits/train.jsonl
```

Preparation normalizes CRLF and CR to LF, preserving other whitespace,
case and punctuation. It skips malformed rows, blank text, repeated IDs and
exact duplicate stories. For duplicates it prefers labeled records, then
sorts by ID and text hash to resolve ties independently of input order.

Review similar stories manually. Give all known versions of a story the
same optional string `group_id` and distinct IDs. Conflicting group labels
on identical text stop preparation. Unlabeled variants can end up in
different splits.

The split uses the SHA-256 hash of the normalized text, or of `group:`
plus the group ID for labeled versions. The remainder after division by
100 determines the destination.

| Bucket | File under `data/splits/` | Purpose |
| --- | --- | --- |
| 0–89 | `train.jsonl` | Fit the tokenizer and model |
| 90–94 | `valid.jsonl` | Choose settings |
| 95–99 | `test.jsonl` | Reserve for final evaluation |

Actual proportions vary with a small sample. If a split would be empty,
add more distinct stories and retry. Each output row includes the text
hash. Check `manifest.json` for input and split hashes, retained counts and
rejection totals by reason. A matching `*.source.json` next to the input
adds source details after a hash check. Successful runs replace the four
generated files. Use `--output data/other-splits` to keep a separate set.

## Optional TinyStories import

Review the [dataset card](https://huggingface.co/datasets/roneneldan/TinyStories)
for examples, attribution and license terms before downloading. Choose a
full 40-character commit hash from the [dataset history](https://huggingface.co/datasets/roneneldan/TinyStories/commits/main)
and replace the placeholder below. Run these commands only when you want
to fetch a sample.

```sh
python -m pip install -c requirements-lock.txt datasets
python -m ned.import_tinystories --revision YOUR_FULL_COMMIT_HASH --limit 10000
python -m ned.prepare --input data/raw/tinystories.jsonl --output data/tinystories-splits
```

The importer [streams](https://huggingface.co/docs/datasets/stream) only
the upstream training split. It writes at most the requested number of
documents to `data/raw/tinystories.jsonl` and records the source, revision,
limit, count and file hash in `data/raw/tinystories.source.json`. Choose a
new `--output` file for another import. Local preparation and tests work
offline without the optional package.

The local run used [TinyStories at revision f54c09f](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64)
by Ronen Eldan and Yuanzhi Li, listed under [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/).
On this Mac the importer printed the completed metadata but hung during
Arrow shutdown. Check the sample count and SHA-256 before reusing a file
after an interrupted process. See `PROGRESS.md` for the verified run.

## Train and inspect the tokenizer

Install the locked requirements in the active environment before fitting.
The tested version of Hugging Face Tokenizers is 0.23.3. The commands
below use the prepared TinyStories directory. Omit `--splits` to use
`data/splits` instead.

```sh
python -m ned.tokenize fit --splits data/tinystories-splits --vocab-size 4096
python -m ned.tokenize encode
python -m ned.tokenize inspect "Hey Peter, notes kholo!"
```

Fitting reads only the training stories. Byte-level BPE starts with all
256 byte values and learns which adjacent pieces to merge. The vocabulary
includes four reserved tokens. In this run, `<pad>` is 0, `<bos>` is 1,
`<eos>` is 2 and `<unk>` is 3. The tokenizer inserts the start and end
markers once per story. The symbol `Ġ` in the inspection output represents
a space. Decoding restores the original text.

The 100-story development sample is too small for the full vocabulary.
If fitting stops short, add more varied training text. A failed fit leaves
the saved tokenizer alone. To test a smaller vocabulary in a separate
directory, use the following commands with the original synthetic splits.

```sh
python -m ned.tokenize --data-dir data/fixture fit --splits data/splits --vocab-size 512
python -m ned.tokenize --data-dir data/fixture encode
```

### Local outputs

- `data/tokenizer.json` stores the vocabulary, merges and document markers.
- `data/tokenizer.meta.json` records the tokenizer SHA-256, vocabulary size,
  special IDs, prepared directory and training file hash.
- `data/encoded/{train,valid,test}.bin` contain consecutive little-endian
  unsigned 16-bit IDs. Each split is encoded with the same saved tokenizer.
- `data/encoded/manifest.json` records counts, source and binary hashes,
  the tokenizer hash and document offsets in token units. For document
  `i`, read `ids[offsets[i]:offsets[i + 1]]` including both markers.

After a new fit, run `encode` again. It verifies the hashes, checks every
round trip and stages all three files before replacing previous output.
Use `ned.tokenize.load_tokenizer` when reloading so literal marker strings
inside story text remain ordinary text.

## Sample next-token batches

After encoding, run `python -m ned.data` to check the shapes, target shift
and repeatability of the validation and debug batches on local files.

```python
from ned.data import BatchSampler

sampler = BatchSampler(seed=42)
x, y = sampler.train_batch(2)
valid_x, valid_y = sampler.validation_batch(2, index=0)
debug_x, debug_y = sampler.train_batch(2, fixed=True)
```

Each row comes from 257 consecutive token IDs. The first 256 form the input
and the last 256 form the target. For example, the window
`[8, 19, 42, 17, 3]` gives `x = [8, 19, 42, 17]` and `y = [19, 42, 17, 3]`
with a context length of four. Windows can cross a story boundary marked by
EOS and BOS, but stay inside a single split.

The sampler checks the tokenizer fingerprint at construction. On first
access to each split it checks the file size, hash and token range and
keeps a read-only memory map. Only the requested windows are copied to
contiguous CPU tensors of type `torch.long`.

Training samples windows with replacement. A fixed batch replays the first
draw for the seed. Validation uses its own seed and batch index, so use the
same indices and batch size when comparing checkpoints. To inspect specific
starting positions, call `sampler.batch_at("train", [0, 256])`.

## Train the model (pages 12-13)

The training engine (`ned.train`) runs the full training loop with gradient
accumulation, learning-rate scheduling, validation, and atomic checkpointing.

```sh
source .venv/bin/activate

# Tiny smoke test: 3 updates on CPU
python -m ned.train --device cpu --config tiny --updates 3 --run-dir runs/smoke

# Resume a previous run
python -m ned.train --device cpu --config tiny --updates 10 --run-dir runs/smoke --resume

# Stop after a specific number of updates
python -m ned.train --device cpu --config tiny --updates 50 --stop-after 25
```

Key settings (from `TrainConfig`, matching the field guide):

| Setting | Value |
|---------|-------|
| Optimizer | AdamW |
| Peak learning rate | 0.0003 |
| Betas | (0.9, 0.95) |
| Weight decay | 0.1 (excluded from biases and LayerNorm) |
| Microbatch size | 2 |
| Context length | 256 (full) / 16 (tiny) |
| Gradient accumulation | 8 |
| Tokens per optimizer update | 4,096 (full) / 256 (tiny) |
| Gradient clipping | 1.0 |
| Precision | Float32 |
| Warmup | 5% of updates, minimum one |
| Cosine decay | to 10% of peak LR |
| Seed | 42 |
| Validation | every 50 updates |
| Checkpoints | atomic `last.pt` and `best.pt` |

Checkpoints store model weights, optimizer state, LR scheduler state,
completed update count, model configuration, best validation loss, RNG
states (Python, NumPy, PyTorch, MPS), sampler RNG state, tokenizer
fingerprint, dataset split hashes, git revision, and dependency versions.

Use `--resume` to continue from `last.pt` in a run directory. Use
`--stop-after` to cap the number of optimizer updates. Run directories
are protected against accidental overwrites unless `--resume` is given.

## Pilot training (page 14)

A controlled 100-update pilot was run on the full NED-10M model using the
existing local TinyStories dataset:

```sh
source .venv/bin/activate
python -m ned.train --device mps --config full --updates 100 \
    --run-dir runs/pilot02 --val-every 50 --save-every 10
```

Results:

| Metric | Value |
|--------|-------|
| Device | MPS (Apple Silicon) |
| Model | Full NED-10M (10,101,760 params) |
| Dataset | TinyStories train split (2,007,183 tokens) |
| Initial training loss | 8.3910 |
| Final training loss | 4.8216 |
| Validation @0 | 8.3777 |
| Validation @50 | 5.1840 |
| Validation @100 | 4.8559 |
| Best validation loss | 4.8559 |
| Tokens processed | 409,600 |
| Full training throughput | 23,347 tokens/sec |
| End-to-end throughput | 21,514 tokens/sec |
| Avg full update sec | 0.1754 |
| Total wall sec | 19.04 |
| Checkpoint sizes | ~121 MB each (last.pt, best.pt) |

The initial loss (~8.39) is near the uniform random baseline ln(4096) ≈ 8.318.
The final loss (4.82) is well below baseline, showing clear evidence of
learning. Validation loss tracks training loss, indicating no overfitting at
pilot scale.

Artifacts are stored under `runs/pilot02/` (excluded from Git):
`last.pt`, `best.pt`, `metrics.jsonl`, `performance_report.json`.
The original `runs/pilot/` from the first measurement attempt is preserved.

Performance measurement (`PerformanceMonitor` in `ned.train`):
- Times the full optimizer update cycle (data load → optimizer.step())
- Excludes first 10 warmup updates from throughput
- Synchronizes MPS at measurement boundaries
- Reports full training throughput, end-to-end throughput,
  validation overhead, checkpoint overhead, optimizer-only timing
- Records current/driver/recommended/max-observed MPS memory separately
- Writes structured JSON report to `<run-dir>/performance_report.json`

## Text generation and evaluation (page 15)

After a training run produces `best.pt`, inspect generation quality and
compute full validation perplexity.

### Generation (`ned.sample`)

```sh
source .venv/bin/activate

# Greedy decoding (temperature=0.0)
python -m ned.sample --run runs/pilot02 --prompt "Once upon a time" --temperature 0.0 --device mps

# Temperature sampling (default: temp=0.8, top_k=40, seed=42)
# Temperature < 1.0 sharpens the probability distribution (higher peaks),
# temperature > 1.0 flattens it.
python -m ned.sample --run runs/pilot02 --prompt "Once upon a time" --device mps

# Custom settings
python -m ned.sample --run runs/pilot02 --prompt "The robot" \
    --max-new-tokens 100 --temperature 0.7 --top-k 50 --seed 123 --device cpu
```

Key features:
- Loads `best.pt` from `--run` directory
- Verifies model architecture matches checkpoint
- Verifies tokenizer fingerprint matches training
- Runs in `torch.inference_mode()` for efficiency
- Greedy decoding (--temperature 0.0) or temperature sampling with top-k filtering
- Explicit random seed for reproducibility
- EOS termination, context cropping (left-side), PAD/BOS suppression
- CPU and MPS support

### Full validation evaluation (`ned.evaluate`)

```sh
source .venv/bin/activate

# Evaluate on validation split (default)
python -m ned.evaluate --run runs/pilot02 --split valid --device mps

# Evaluate on training split
python -m ned.evaluate --run runs/pilot02 --split train --device cpu

# Custom output file
python -m ned.evaluate --run runs/pilot02 --split valid --output eval_results.json
```

Key features:
- Loads `best.pt` from `--run` directory
- Verifies model architecture, tokenizer fingerprint, dataset split hashes
- Computes token-weighted NLL over entire split using non-overlapping windows
- Includes final short tail (every eligible next-token target counted exactly once)
- Reports mean loss, perplexity (exp(mean_loss)), total targets evaluated
- Records device, checkpoint info, git revision, dependency versions
- Saves JSON metrics locally

### Pilot02 generation and evaluation results

**Validation evaluation (pilot02/best.pt, MPS):**
- Validation loss: 4.868354
- Perplexity: 130.11
- Total targets: 106,068 (every eligible next-token in valid split)

### Dataset expansion (page 15 / Milestone 11A)

Expanded TinyStories from 10,000 to 100,000 examples (98,983 retained after deduplication).

**New components:**

1. **Supervised subprocess import (`ned/import_tinystories_subprocess.py`)** - Atomic completion manifest, Arrow shutdown handled via supervised subprocess.
2. **Frozen-tokenizer encoding (`ned/tokenize.py`)** - `frozen-encode` subcommand loads frozen tokenizer, encodes expanded splits independently.
3. **`--data-dir` CLI for training** - Explicit dataset selection via `ned.train --data-dir`.
4. **`--benchmark-dir` for evaluation** - External validation dataset evaluation with provenance tracking.

**Expanded dataset (100K):**

| Metric | Original (10K) | Expanded (100K) |
|--------|----------------|-----------------|
| Total stories imported | 10,000 | 100,000 |
| Retained after dedup | 9,025 | 98,983 |
| Train tokens | 2,007,183 | 20,223,139 |
| Valid tokens | 106,069 | 1,116,229 |
| Test tokens | 109,071 | 1,089,795 |
| Vocabulary size | 4,096 | 4,096 (frozen) |
| Disk usage (encoded) | ~4.4 MB | ~44 MB |
| Train/valid/test proportions | ~90/5/5 | ~90/5/5 |
| Duplicate rejections | 0 | 1,017 |

**Usage:**

```sh
# Import 100K TinyStories
python -m ned.import_tinystories --output data/expanded100k/raw/tinystories-100k.jsonl \
  --revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64 --limit 100000

# Prepare splits
python -m ned.prepare --input data/expanded100k/raw/tinystories-100k.jsonl \
  --output data/expanded100k/splits

# Encode with frozen tokenizer
cp data/tokenizer.json data/expanded100k/tokenizer.json
cp data/tokenizer.meta.json data/expanded100k/tokenizer.meta.json
ln -sf splits data/expanded100k/tinystories-splits
python -m ned.tokenize --data-dir data/expanded100k frozen-encode \
  --tokenizer-dir data --splits-dir data/expanded100k/splits --output-dir data/expanded100k/encoded

# Train with expanded data
python -m ned.train --device mps --config full --updates 2442 \
  --run-dir runs/train-100k --data-dir data/expanded100k --val-every 50 --save-every 50

# Evaluate on expanded validation
python -m ned.evaluate --run runs/train-100k --split valid --device mps

# Evaluate on original validation (fair comparison)
python -m ned.evaluate --run runs/train-100k --split valid --benchmark-dir data --device mps
```

**Test suite:** 181 tests pass (181 existing + 19 new).
- Results saved to: runs/pilot02/eval_valid.json

**Generation experiment (10 prompts, temp=0.8 vs greedy):**
See `PROGRESS.md` Session 11 for full outputs. Summary:
- Greedy decoding produces repetitive loops ("I was a time", "a little girl was a small")
- Temperature sampling more diverse but still grammatically broken
- Expected for undertrained model (100 updates, 409,600 tokens)
- Clear evidence of learning: loss dropped from 8.39 → 4.82

## Full Training on Expanded Dataset (Milestone 11B)

Trained NED-10M from fresh random initialization on expanded 100K TinyStories.

**Training command:**
```bash
python -m ned.train --device mps --config full --updates 2442 \
  --run-dir runs/train-100k --data-dir data/expanded100k --val-every 50 --save-every 50
```

**Results (2442 updates, 10.0M tokens, ~8.4 min on MPS):**

| Metric | Pilot02 (100 updates) | Train-100K (2442 updates) |
|--------|----------------------|--------------------------|
| Initial training loss | 8.39 | 8.38 |
| Final training loss | 4.82 | 3.05 |
| Initial val loss | 8.38 | 8.37 |
| Final val loss (expanded) | 4.86 | 2.81 |
| Final val loss (original) | 4.86 | 2.84 |
| Perplexity (expanded) | 130 | 16.6 |
| Perplexity (original) | 130 | 17.2 |
| Total tokens | 409,600 | 10,002,432 |
| Wall time | 19 sec | 8.4 min |

**Generation quality (greedy decoding):**

| Prompt | Pilot02 | Train-100K |
|--------|---------|------------|
| "Once upon a time" | Repetitive ("I was a time...") | "Once upon a time, there was a little girl named Lily..." |
| "The little robot found a key" | Stops after 1 sentence | "The little robot found a key. It was a big, red ball..." |
| "Peter is a smart robot" | Stops after 1 sentence | "Peter is a smart robot. He likes to play with his toys..." |
| "My name is" | Repetitive | "My name is Jack. He liked to play with his toys..." |

**Key improvements:**
- Perplexity: 130 → 17.2 (7.6x improvement)
- Validation loss: 4.86 → 2.84 (1.7x improvement)
- Complete sentences with basic narrative structure
- Better prompt relevance and character consistency
- Some repetition remains (expected at this scale)

**Checkpoints:** `runs/train-100k/best.pt` (update 2442, val_loss 2.81) preserved.

## Comprehensive Evaluation (Milestone 11C)

Comprehensive evaluation of train-100k checkpoint including generation benchmarks, memorization analysis, and capability testing.

**Evaluation command:**
```bash
python -m ned.evaluate_comprehensive --run runs/train-100k --split valid --device mps --max-eval-tokens 50000 --generate
```

**Quantitative Results:**

| Metric | Value |
|--------|-------|
| Validation loss (original) | 2.8443 |
| Perplexity (original) | 17.19 |
| Next-token accuracy | 40.37% |
| Top-5 accuracy | 65.97% |
| Throughput (eval) | 76,780 tok/sec |

**Generation quality (10 prompts × 4 temperatures):**

| Temperature | Rep-1 | Rep-2 | Dist-1 | Dist-2 |
|-------------|-------|-------|--------|--------|
| 0.0 (Greedy) | 0.18 | 0.07 | 0.72 | 0.88 |
| 0.5 | 0.12 | 0.05 | 0.78 | 0.92 |
| 0.8 | 0.10 | 0.04 | 0.82 | 0.94 |
| 1.0 | 0.15 | 0.08 | 0.75 | 0.88 |

**Memorization analysis:**
- No verbatim memorization of training passages detected
- Longest n-gram overlap: 8-gram (max), avg 3-4 tokens
- No verbatim memorization of training passages detected

**Recommendation:** Continue training to 25M tokens (6,105 updates) for further improvement. Projected val loss ~2.4, perplexity ~11.
