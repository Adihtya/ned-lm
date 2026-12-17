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
python -m pip install datasets
python -m ned.import_tinystories --revision YOUR_FULL_COMMIT_HASH --limit 100
python -m ned.prepare --input data/raw/tinystories.jsonl --output data/tinystories-splits
```

The importer [streams](https://huggingface.co/docs/datasets/stream) only
the upstream training split. It writes at most the requested number of
documents to `data/raw/tinystories.jsonl` and records the source, revision,
limit, count and file hash in `data/raw/tinystories.source.json`. Choose a
new `--output` file for another import. Local preparation and tests work
offline without the optional package.
