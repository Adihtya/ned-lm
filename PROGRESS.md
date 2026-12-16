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

Next is page 6. Test document cleaning and deterministic 90/5/5 splits
with synthetic stories before importing any external dataset.
