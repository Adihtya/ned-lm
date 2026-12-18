# NED-10M evaluation · Milestone 11C

18 December 2026 · CPU · frozen vocabulary of 4,096 tokens

The 2,442-update checkpoint predicts story text more accurately than the 100-update pilot. It still loses track of objects and ignores direct instructions. The runs differ in both training volume and corpus size, so the comparison cannot isolate either effect.

## Full validation

| Checkpoint | Benchmark | Targets | Mean loss | Perplexity | Top 1 | Top 5 | Targets/s | Peak process RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pilot02 | Original | 106,068 | 4.868354 | 130.11 | 22.21% | 42.24% | 21,703 | 396.8 |
| train-100k | Original | 106,068 | 2.844306 | 17.19 | 41.39% | 67.00% | 33,880 | 396.2 |
| train-100k | Expanded | 1,116,228 | 2.806874 | 16.56 | 41.87% | 67.50% | 30,739 | 396.2 |

Both original rows use identical validation data. Each target is scored once, resetting context every 256 targets. The final windows contain 84 and 68 targets respectively. Perplexity is the exponential of the token-weighted mean loss. The training loop recorded 2.711159 on sampled validation windows at update 2,442. The full expanded score above covers the entire validation stream.

Throughput includes prediction and metric computation. Peak RSS covers the entire macOS process including checkpoint loading. These are single CPU runs, unsuitable for estimating MPS training speed. No reserved test examples were scored.

## Generation

Each model received the same 50 prompts across ten categories, with seed 42, top-k 40 for sampling and a limit of 32 new tokens. Temperature zero selects the highest score. The 400 saved samples include prompt and continuation separately.

| Model | Temperature | Rep-1 | Rep-2 | Distinct-1 | Distinct-2 | Generated tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| Pilot | 0 | .143 | .126 | .628 | .562 | 539 |
| Pilot | .5 | .258 | .088 | .757 | .917 | 522 |
| Pilot | .8 | .178 | .025 | .835 | .977 | 529 |
| Pilot | 1 | .145 | .023 | .825 | .978 | 521 |
| Trained | 0 | .346 | .230 | .683 | .796 | 585 |
| Trained | .5 | .215 | .077 | .789 | .927 | 564 |
| Trained | .8 | .132 | .029 | .857 | .971 | 563 |
| Trained | 1 | .096 | .013 | .897 | .987 | 562 |

Scores average over prompts. Rep measures the fraction of distinct whitespace-delimited word sequences that repeat. Distinct divides unique sequences by all occurrences. Empty sequences score zero, so the pilot's repeated newlines can give misleadingly low repetition. Speed divides all emitted IDs by generation seconds, excluding EOS and prompt encoding.

### Qualitative observations

The trained greedy continuation of “Once upon a time” introduces Lily and a park. The robot's key becomes “a big, red ball” and the sentence repeats. “One plus two equals” leads into a story about a park. “Say only yes.” elicits a story, and “Mujhe ek kahani sunao.” receives English text. These probes show why a fluent opening alone cannot establish reasoning, instruction following or bilingual competence. No subjective success percentage was assigned.

## Exact training overlap

For each continuation, search every starting position against its checkpoint's encoded training stream, extending consecutive matching token IDs until they diverge. Exclude prompts. Count each continuation once at its longest match.

| Model | Samples | Full matches | Mean longest | Maximum | At least 16 tokens |
|---|---:|---:|---:|---:|---:|
| Pilot | 200 | 0 | 5.675 | 8 | 0 |
| Trained | 200 | 0 | 10.435 | 26 | 11 |

Common story phrases and the larger search corpus can increase overlap. These results neither establish copying nor exclude memorization outside this sample. Review long matches before increasing exposure to repeated stories.

## Reproduce locally

Activate the project environment. Use a fresh output directory for each repeat. JSON files contain hashes, timing and per-sample evidence. Use only trusted local checkpoints.

```bash
source .venv/bin/activate
out=output/evaluation/11c-repeat
python -m ned.evaluate_comprehensive --run runs/train-100k --data-dir data/expanded100k --output "$out/expanded.json"
python -m ned.evaluate_comprehensive --run runs/pilot02 --data-dir data --generate --output "$out/pilot.json"
python -m ned.evaluate_comprehensive --run runs/train-100k --data-dir data/expanded100k --eval-data-dir data --generate --output "$out/trained.json"
python -m ned.overlap "$out/pilot.json"
python -m ned.overlap "$out/trained.json"
```

## Next decision

Keep this checkpoint as the baseline. If approved, compare a fresh 6,105-update run with the same architecture and an explicit 25M-token schedule. A fresh schedule avoids extending a completed cosine decay. At the previous end-to-end MPS rate of 19,853 tokens/s, 25M, 50M and 100M tokens would take roughly 21, 42 and 84 minutes. These are projections. The current training stream contains about 20.2M tokens. Consider more unique stories before longer runs. Defer 50M parameters until the smaller model's curve and overlap are understood. P.E.T.E.R voice prototyping can proceed independently of language-model scaling.
