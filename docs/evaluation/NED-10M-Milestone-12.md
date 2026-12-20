# NED-10M · Milestone 12

The 25M-token run improved next-token prediction on both TinyStories validation sets. It still answers direct instructions with story continuations.

## Training history

The intended restart of `runs/train-25m` cannot be verified. That run logged through 2,735 and retains a checkpoint at 2,700. The separate `runs/train-25m-new` log begins at zero with a distinct loss history. Treat it as a fresh experiment. No RNG source fix appears in the reviewed diff.

The M5 MacBook Air (16 GB) ran PyTorch 2.15 on MPS. The decoder retained 10,101,760 parameters, six blocks, width 320, frozen 4,096-entry vocabulary and 256 positions. The expanded TinyStories training stream has 20,223,139 tokens. AdamW used a peak rate of 0.0003, 5% warmup, cosine decay and clipping at 1.0. Eight microbatches of 2 × 256 provided 4,096 targets per update.

The run took 3,269.75 seconds at 7,648 end-to-end tokens/s. It finished at 6,105 updates (25,006,080 tokens). The best sampled loss was 2.227741 at update 6,100 (24,985,600 tokens). Full validation below uses that checkpoint.

## CPU validation

| Benchmark | Run | Targets | Loss | Perplexity | Top 1 | Top 5 |
|---|---|---:|---:|---:|---:|---:|
| Original | Pilot | 106,068 | 4.8684 | 130.11 | 22.21% | 42.24% |
| Original | 10M | 106,068 | 2.8443 | 17.19 | 41.39% | 67.00% |
| Original | 25M | 106,068 | 2.3567 | 10.56 | 48.33% | 74.37% |
| Expanded | 10M | 1,116,228 | 2.8069 | 16.56 | 41.87% | 67.50% |
| Expanded | 25M | 1,116,228 | 2.3174 | 10.15 | 48.66% | 74.86% |

Original accuracy rose 6.94 percentage points from 10M to 25M. Two budgets cannot establish a scaling curve. See [11C](NED-10M-Milestone-11C.md) for the earlier measurements and metric definitions.

## Generation and overlap

The same 50 prompts used seed 42, top-k 40 and at most 32 new tokens. All 200 continuations contained text.

| Temperature | Rep-1 | Rep-2 | Distinct-1 | Distinct-2 | Mean length | Tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| Greedy | .332 | .210 | .717 | .837 | 31.90 | 594 |
| .5 | .175 | .049 | .833 | .952 | 32 | 554 |
| .8 | .128 | .018 | .870 | .984 | 31.86 | 555 |
| 1 | .092 | .009 | .906 | .992 | 32 | 571 |

After “The little robot found a key.” greedy decoding produced “It was a big, shiny key.” The earlier model switched to a ball. “Say only yes.” produced “She was very excited to go to the park.” The Hinglish prompt “Mujhe ek kahani sunao.” elicited English. These examples motivate studying dialogue and multilingual data.

No continuation matched the training stream in full. Longest exact overlap reached 28 tokens. Counts reaching 8, 16 and 24 tokens were 171, 14 and 3 respectively. The 10M model had 11 reaching 16. This sample cannot rule out memorization.

## Reproduction

Use a new directory for each repeat. In the existing local results, both trained.json and expanded.json use expanded validation. Only original.json covers original validation.

```bash
source .venv/bin/activate
out=output/evaluation/12-repeat
python -m ned.evaluate_comprehensive --run runs/train-25m-new --data-dir data/expanded100k --eval-data-dir data --device cpu --output "$out/original.json"
python -m ned.evaluate_comprehensive --run runs/train-25m-new --data-dir data/expanded100k --device cpu --generate --output "$out/trained.json"
python -m ned.overlap "$out/trained.json"
```

Next, research data sources for dialogue and instructions before changing the training budget.
