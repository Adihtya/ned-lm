# NED-10M and P.E.T.E.R
## Start here
Aditya Chaudhari  /  Local development handbook  /  17 December 2026
NED is your experimental language model. P.E.T.E.R is the assistant you want to build around a set of useful, controlled actions. The first can continue text. The second has to understand a request, check permission, use a tool and report what actually happened.
## What to do today
1. Finish checking the expanded dataset work in the existing NED terminal. The larger training run has not started in this snapshot. No need to download stories or train the tokenizer again.
2. Start a separate P.E.T.E.R workspace now. Build one text-only example that turns "open notes" into a proposed action. Keep the executor fake. You can do this before NED improves.
3. When the data checks pass, decide whether to run the longer NED experiment. Compare both checkpoints on the same validation stories. Keep the results even if they disappoint.
4. Only after the assistant baseline works, test NED as an optional intent classifier. Keep whichever approach makes fewer mistakes on unseen requests.
## How to use this handbook
Pages 2-4 cover recovery, measured results and how the model works. Pages 5-7 cover verification, training and evaluation. Pages 8-10 cover the assistant, model integration and release. Pages 11-12 contain prompts to paste into a coding assistant, one at a time.
> First success for P.E.T.E.R: "Notes kholo" produces an OPEN proposal for Notes. "Don't open Notes" produces NONE. Neither request actually launches an app.
This is a snapshot and a proposed roadmap. Verify the live files before acting. The commands in later phases are instructions for future use. Creating this handbook did not launch training or connect any device.

# Recover the workspace
## Return to the same Mac
Open a terminal or a cmux pane. Finish any active edits in the existing session first. Avoid two assistants editing the same checkout. The following commands inspect the project and use the existing environment.
```
cd /Users/adityachaudhari/ned-lm
source .venv/bin/activate
git status --short --branch
git log -5 --oneline
python -m ned.doctor
python -m ned.data
python -m ned.train --help
python -m ned.evaluate --help
```
Use claude or opencode if installed and available. Paste the recovery prompt on page 11. The Python commands also work directly in a terminal without an AI subscription. A coding assistant may have its own usage limits.
## Where to look
AGENTS.md holds the working rules. PROGRESS.md records milestones. README.md describes the commands. The original manual is at /Users/adityachaudhari/NED-10M-Guide.pdf. The earlier summary PDF covers only the first five milestones.
data/ contains the original tokenizer, data/encoded/ contains the original benchmark, and data/expanded100k/ contains the larger corpus. data/splits/ is the early synthetic fixture. Do not confuse it with data/tinystories-splits/.
runs/pilot02/best.pt is the reference model. last.pt is for recovery. metrics.jsonl, performance_report.json and eval_valid.json contain the evidence. Preserve runs/pilot/ and runs/debug_overfit/ too.
## Protect your work
The private remote is https://github.com/Adihtya/ned-lm. Git alone will not recover ignored data or weights. Make a separate private backup of data/, runs/, output/ and untracked notes on a trusted drive. Verify it opens. Compare important files with shasum -a 256 on both copies.
On a new Mac, restore the reviewed code and local artifacts. Recreate .venv with python3.12 -m venv .venv, activate it, then run python -m pip install -r requirements-lock.txt. The optional importer also uses datasets. Only load trusted local checkpoints.

# What we built
## Milestones 1-5   /   Data pipeline
01  Environment. Python 3.12.15 and PyTorch 2.15.0 in .venv. We verified matrix multiplication and backpropagation on CPU and Apple MPS on the 16 GB Mac. See ned/doctor.py.
02  Design. ned/config.py defines the full 10,101,760-parameter model and a 30,080-parameter test model. Tests check the counts and invalid head dimensions.
03  Data. ned/prepare.py normalizes line endings, rejects blank or invalid stories, removes exact duplicates and splits by stable hash. We first used 100 synthetic stories. Known versions can share a group ID. Hashes alone cannot detect paraphrases.
04  Vocabulary. ned/tokenize.py trained a 4,096-entry byte-level BPE tokenizer on 9,025 training stories from the original 10,000. We pinned tokenizers 0.23.3. All 10,000 stories decoded exactly.
05  Batches. ned/data.py reads memory-mapped files and copies selected windows. Fixed validation and debug batches stay stable as training draws random windows.
## Milestones 6-10   /   The neural network
06  Decoder. ned/model.py implements causal self-attention, six independent blocks, embeddings and the output layer. Tests checked gradients and future-token leakage.
07  Learning check. ned/debug_overfit.py trained the two-block tiny model on one sequence for 500 updates. Loss fell from 4.190 to 0.00225 and accuracy reached 100%. This proves memorization of that batch.
08  Training. ned/train.py implements AdamW, accumulation, clipping, scheduling, validation, logging and checkpoint recovery. A CPU test compared continuous and resumed runs.
09  Pilot. The full model processed 409,600 targets. The first timer measured only the optimizer. The corrected pilot02 measured 23,347 targets/s during steady training and 21,514/s end to end.
10  Generation. ned/sample.py and ned/evaluate.py generated text and measured full validation loss. The pilot learned short phrases but often repeated itself or ignored prompts.
> Milestone 11A expanded the corpus. The base model still has just the pilot training at this snapshot. A larger dataset changes no weights until training runs.

# How NED predicts a token
## Follow one training example
The tokenizer starts with 256 byte values, then learns common pairs. It reserves 0 for padding, 1 for the start of a story, 2 for the end and 3 for unknown tokens. Encoding Hindi or emoji successfully does not establish understanding.
```
Hey Peter, notes kholo!
[1, 2076, 2577, 15, 411, 320, 405, 75, 1604, 82, 4, 2]

Example raw window    8   19   42   17    3
Input x               8   19   42   17
Target y             19   42   17    3
```
After 8 and 19, the correct next token is 42. Training uses 257 IDs per row for 256 predictions. A causal mask prevents position two from reading the answer at position three.
## Inside the full decoder
1. Two rows of 256 integer IDs enter the model. Token and position tables turn them into a tensor of shape (2, 256, 320). Position vectors tell the model where each token appears.
2. Attention builds queries, keys and values. A query scores visible keys, and softmax turns the scores into weights for combining values. Five heads each work with 64 features. The dot products are divided by the square root of 64, which is 8.
3. Each of six blocks combines attention with a feed-forward network that expands 320 features to 1,280 and returns to 320. Pre-LayerNorm stabilizes the input. Residual additions preserve a direct path for information and gradients. Dropout is 10% during training.
4. Final normalization and a separate output matrix produce (2, 256, 4096) scores. Cross-entropy penalizes low probability for the correct target. Backpropagation calculates gradients. AdamW changes the weights.
## When generating
Start with BOS and a prompt without terminal EOS. Choose one next ID, append it and repeat using the latest 256 IDs. Stop at EOS or the limit. Greedy takes the highest score. Temperature 0.8 sharpens the distribution and top-k 40 limits sampling to 40 choices. Both can repeat.

# Finish 11A before training
## What is already on disk
The importer requested the first 100,000 TinyStories training examples. Cleaning rejected 1,000 duplicates and 17 empty records. The expanded tokenizer is a frozen copy. The original sample is contained within the larger import, so do not concatenate the two.
```
                         Original         Expanded
Retained stories           10,000           98,983
Train stories               9,025           89,199
Validation stories            485            4,959
Test stories                  490            4,825
Training tokens         2,007,183       20,223,139
Validation tokens         106,069        1,116,229
Test tokens               109,071        1,089,795
Total tokens            2,222,323       22,429,163
```
## Confirm the live status
The last reviewed expansion commit was 8c0255c, one commit ahead of the tracked remote. Importer tests were being edited. The last observed suite reported 166 passed and 5 skipped. Check again after the active editor finishes. Do not assume this is still the latest state.
```
git status --short --branch
git diff --stat
git log --oneline origin/main..HEAD
python -m pytest -q -rs
shasum -a 256 data/tokenizer.json data/expanded100k/tokenizer.json
```
The hashes must match. Review skipped tests, particularly incomplete downloads and Arrow shutdown. A timeout alone cannot prove success. Ensure importer tests use offline fixtures before running them. Keep test data reserved for final scoring.
## Go or wait
Confirm --data-dir reaches the trainer and the selected training file has 20,223,139 IDs. Confirm zero exact overlap with original validation and test texts. Require original validation hash checks, accurate benchmark provenance and a batch with x[:, 1:] equal to y[:, :-1].
> If anything is wrong, stop here. Ask the existing assistant to repair the smallest failing case. Do not download the data again or weaken the integrity checks.

# 11B   /   Train a fresh baseline
## Only after you choose to start
Use fresh weights to measure this training recipe. The pilot has its own finished schedule. Keep it for comparison. This experiment changes both corpus and training budget, so it cannot isolate the effect of more data alone.
Connect power, check available space with df -h . and monitor memory pressure. Confirm MPS in ned.doctor. Check that runs/base100k01 does not exist. If it exists, inspect it first. Never reuse it for a new experiment.
```
python -m ned.train --device mps --config full \
  --data-dir data/expanded100k --updates 2442 \
  --run-dir runs/base100k01 --val-every 50 --save-every 50
```
Two sequences times 256 targets times eight accumulated microbatches gives 4,096 targets per optimizer update. 2,442 updates process 10,002,432 targets, about 49.5% of training corpus size by volume. Sampling can repeat windows and leave gaps.
## Watch the experiment
The planned defaults are float32, AdamW, peak learning rate 0.0003, betas 0.9 and 0.95, weight decay 0.1, clipping at 1.0, 5% warmup, cosine decay and seed 42. Confirm them in the current code. The pilot suggests about eight minutes, with longer times possible.
In another pane, from the same project directory, run the following once logging starts. Press Ctrl+C in the monitoring pane to stop watching.
```
tail -f runs/base100k01/metrics.jsonl
```
Watch fixed validation loss every 50 updates. Review a sustained rise over four checks while training loss falls. Stop on nonfinite values or critical memory pressure. Keep best.pt for comparison. If a run stops, inspect logs and the last completed checkpoint before deciding to resume.
## Resume the same experiment
Only after interruption, use the same command above with --resume appended. Keep --updates 2442 as the total, the same data, device and run directory. Recovery starts from last.pt. Up to one save interval of work may need repeating. Never resume from a different corpus.

# 11C   /   Decide what improved
## Compare on the original validation set
The corrected pilot took 19.04 seconds. Its fixed-window loss fell from 8.3777 to 4.8559. Full validation scored 106,068 targets with loss 4.868354 and perplexity 130.11. The smaller sample and the full split are different measurements.
Use the following after training and after verifying --benchmark-dir. Use a new output filename if the report already exists. The new training directory is data/expanded100k. The comparison benchmark is the original data directory.
```
python -m ned.evaluate --run runs/base100k01 --device mps \
  --data-dir data/expanded100k --benchmark-dir data \
  --split valid --output runs/base100k01/original-valid-v1.json

python -m ned.sample --run runs/base100k01 --device mps \
  --data-dir data/expanded100k --prompt "The little robot found a key" \
  --temperature 0.8 --top-k 40 --seed 42 --max-new-tokens 100
```
Compare against runs/pilot02/eval_valid.json. To sample the pilot, replace the run with runs/pilot02 and the data directory with data. Compare greedy using --temperature 0 and sampling with seeds 42, 123 and 2026. Count actual generated IDs per second, excluding prompt IDs.
## Keep the prompts constant
Once upon a time / The little robot found a key / My name is / The sun was shining / One day, a little girl / Peter is a smart robot / Hello, how are you? / The cat was sitting / There was a magical box / The dog and the little boy
## Choose the next move
Perplexity is exp(mean loss across scored targets). Lower is better on the same benchmark. Compare raw outputs for loops, early stops, coherent sentences and whether the story follows the prompt. Save failures alongside improvements.
If both measures improve, test more training with a new budget. If only training loss improves, inspect overfitting and data overlap. If all metrics stall, debug the learning rate and sampling before scaling. Keep test scoring until the model and settings are final.

# P.E.T.E.R   /   Start today
## First build a small text assistant
P.E.T.E.R is the proposed assistant application. NED is one possible component. You can develop the application while NED learns stories. The first goal is a typed command, a correct interpretation and a clear preview. No real applications need to open.
If you already have a P.E.T.E.R checkout, inspect it first. Otherwise use a separate directory in another terminal. These commands create a new local project only if the directory is new. Run them one line at a time. Stop if mkdir reports that it exists.
```
mkdir ~/peter
cd ~/peter
git init
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install pytest
```
## P1   /   One command from end to end
Proposed files: peter/intent.py parses text, peter/policy.py checks the proposal, peter/actions.py contains a fake runner, peter/__main__.py handles terminal input and tests/test_intent.py verifies behavior. Start with the Python standard library and pytest.
```
Typed request         Intent     Target     Expected response
open notes            OPEN       Notes      Preview only
notes kholo           OPEN       Notes      Preview only
close maps            CLOSE      Maps       Preview only
what is a calendar    ASK        none       Explain scope
do not open notes     NONE       none       No action
he said "open notes"  NONE       none       No action
open it               CLARIFY    none       Ask which app
```
Handle negation, quotes and ambiguous requests before matching actions. Limit recognized targets to explicit aliases. Reject unknown labels, chained requests and unexpected fields. The first version should say what it would do, without pretending it already did it.
> P1 passes when tests prove that only explicit supported commands produce proposals and every case has zero real side effects. A working text-only demo is your first P.E.T.E.R milestone.

# From preview to useful actions
## P2   /   Permission and confirmation
Keep proposals separate from execution. A proposal contains an intent and an optional canonical target. The policy decides whether the action is supported. Show the exact action and target, then ask the user. Never let model output supply confirmation.
```
User        "Notes kholo"
Parser      {"intent": "OPEN", "target": "Notes"}
Policy      Supported target. Confirmation required.
Assistant   "Open Notes on this Mac?"
User        "Cancel"
Result      No action. No pending request.
```
Bind approval to one pending action. Cancel on timeout, changed target or rejection. Test denial, expiry, repeated confirmation and unknown apps with the fake runner. Store only minimal local event information. Avoid recording private messages or credentials.
## P3   /   Optional Mac integration
After explicit approval for real integration, begin with OPEN for one allowlisted app on your own Mac. Map a fixed app ID to a fixed platform call. Never send user text or generated text directly to a shell. Keep a dry-run option and a visible way to cancel.
Verify success from the platform response before claiming an action occurred. Leave CLOSE disabled until unsaved work and cancellation are handled. Treat file changes, messages and purchases as separate future permissions.
## P4   /   Add a conversation layer
Add a help screen and limited clarification memory first. For "open it", ask which app. Do not infer consent from a previous conversation. A general chat feature needs its own quality and privacy evaluation. Story generation alone will not provide reliable answers.
## P5   /   Add voice last
Start with push-to-talk, an obvious recording indicator and visible transcription. Keep microphone permission separate from action permission. Route transcripts through the same policy. Test misheard names, background speech, negation and cancellation. Avoid always-on listening in the first version.
> You can ship a useful typed preview before a model is involved. Keep the rules-based parser as a fallback and a benchmark throughout development.

# 12   /   Test NED inside P.E.T.E.R
## When to connect the projects
Begin this experiment after the text assistant passes P1 and P2 and you have chosen a base checkpoint. The first connection is offline. NED proposes a label. P.E.T.E.R resolves the target, checks permissions and owns execution. Use a fake runner for the whole experiment.
## A   /   Build a fair benchmark
Write original examples for OPEN, CLOSE, ASK, NONE and CLARIFY. Start with about 50 per label as a development sample. Include negatives, quotes, typos, indirect speech and English and Hinglish variations. Hold out entire phrase families and unseen app names. Keep private conversations out.
Compare the baseline rules and the model on the same examples. Track how many harmless requests become OPEN or CLOSE, how many valid commands are missed and which labels get confused. Correct app selection matters separately.
## B   /   Train a separate candidate
Keep base100k01 untouched. When you authorize intent training, initialize a separate runs/intent01 from a copy of the chosen base weights. Use the same tokenizer, a fresh optimizer and a smaller starting learning rate such as 0.00003.
Use a fixed request and label format. Compute loss on the answer and EOS only. Mask prompt and padding targets with -100. Test the shifted labels so the first answer token is supervised. Labels can span several tokens.
## C   /   Decide whether to keep it
Report per-label recall, exact label accuracy, a confusion matrix and every false action proposal. Reject unknown or malformed output. If rules are safer or more accurate, keep the rules. Even zero errors on a small test set cannot guarantee safety.
## D   /   Release privately
Freeze the final settings, score the reserved story test split once and keep intent evaluation separate. Export trusted weights, config, tokenizer, metrics, prompts, samples, hashes and a model card. Include data sources and limitations. Check that a clean environment reproduces a greedy sample.
> Record each decision with the date, Git revision, data and tokenizer hashes, device, seed, commands, metrics, errors and next smallest experiment. Never rely on one chat session as the only project record.

# Copy-ready prompts   /   NED
## 1   Recover context in any new session
```
Act as my senior PyTorch engineer and teacher. I am Aditya.
Work in ~/ned-lm. Read AGENTS.md, PROGRESS.md, README.md and
output/handover/NED-PETER-Handbook.md. Inspect Git, active edits,
the local data manifests and runs. Use .venv. My last known
milestone was 11A, expanding TinyStories to 100K. Verify live state.
Explain shapes and list files before coding. Preserve other edits.
Use synthetic CPU tests, then the full suite. Report real commands,
exit codes and results. Never upload data, push, replace runs or
launch training without explicit permission. First summarize what
is complete, what is missing and the next smallest verification.
```
## 2   Finish 11A checks
```
Continue the current 11A verification only. Coordinate with any
active editor. Inspect pytest skip reasons. Replace placeholder
import tests with deterministic offline subprocess fixtures. Verify
timeout after completion, partial downloads and corrupt manifests.
Test --data-dir and --benchmark-dir with distinct fixtures. Record
the training split hash separately from the scored benchmark hash.
Check original and expanded hashes, no held-out overlap, frozen
tokenizer identity and the real (2, 256) batch shift. Do not
redownload or train. Report outstanding failures and update notes.
```
## 3   Only paste when ready to authorize 11B
```
I authorize one fresh NED-10M MPS run after the 11A checks pass.
Use the page 6 command in my handbook. Confirm the expanded data
has 20,223,139 training IDs, the run path is new, and the frozen
tokenizer matches. Preserve all old files. Run 2,442 updates only.
Watch loss, gradients and memory. Stop safely on nonfinite values
or critical pressure. Record throughput, wall time, best validation
and checkpoint paths. No test scoring, extra runs or Git push.
```
## 4   Compare the models
```
Run page 7 on validation only. Verify 106,068 original targets.
Compare pilot02 and the new best checkpoint using fixed prompts
and seeds. Save unedited samples and metrics in a new directory.
Report loops, prompt relevance, actual token counts and failures.
No new training. Recommend one next experiment with evidence.
```

# Copy-ready prompts   /   P.E.T.E.R
## 1   First session in the assistant workspace
```
I am Aditya, learning Python. We are building P.E.T.E.R, a local
Mac assistant. Inspect the current workspace first. Keep ~/ned-lm
untouched. Implement P1 only, a typed CLI with a fake action runner.
Use Python 3.12 and pytest. Separate parsing, policy and execution.
Recognize OPEN, CLOSE, ASK, NONE and CLARIFY. Support "notes kholo".
Test "do not open notes", quoted requests, "open it", empty input,
unseen apps, multiple commands, and command-like malicious text.
Show the proposed intent and target. No shell, real actions, model
calls, microphone, cloud services or private message storage.
Add README.md, AGENTS.md, PROGRESS.md and .gitignore. Use a local
.venv. Run tests and demonstrate the CLI. Stop before integration.
```
## 2   Confirmations after P1 passes
```
Implement P2 with the fake runner only. Require a separate user
confirmation tied to the exact app and operation. Expire pending
requests. Reject invalid targets, duplicate approval, stale approval,
cancellation and changed targets. Test every refusal. No real apps.
Document what is allowed and what remains disabled. Stop after P2.
```
## 3   Evaluate NED after the base model is ready
```
Design the offline intent experiment on page 10 of the handbook.
Start with original synthetic English and Hinglish examples and
a rules baseline. Keep families and unseen targets held out. Test
answer-only masking and evaluate false actions before integration.
No real app calls. Ask before model training. Preserve base weights.
```
## End every session with a handover
```
Record what changed, exact commands and exit codes, measurements,
remaining problems and one next step in PROGRESS.md. Show git
status and review the diff, including new files. Stage only reviewed
source, tests and documentation. Never commit datasets, local runs,
credentials or model weights. Wait for my permission before pushing.
```
Keep a private copy of this handbook outside the checkout. Your source of truth is the current repo, local artifacts and verified results. You can resume in another tool without the original chat.
