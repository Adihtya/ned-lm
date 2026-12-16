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
