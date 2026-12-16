# Session 01 · Environment verified

Python 3.12.15 and PyTorch 2.15.0 in .venv. Use MPS for planned training
on the Mac. The sandbox reports MPS unavailable and selects CPU.

After `source .venv/bin/activate`, all checks exited 0.

- `python -m pytest -q tests/test_doctor.py` passed one CPU test.
- `python -m ned.doctor --device cpu` and `python -m ned.doctor` passed on CPU.
- `.venv/bin/python -m ned.doctor` outside the sandbox selected MPS and passed.
- Both devices produced a 2×2 matrix of sixes and gradients of 4 and 2.
- `python -m pytest -q` passed one test.

Next is page 5. Implement the frozen configuration and independently verify
the 10,101,760 parameter count and invalid head dimensions. No training yet.
