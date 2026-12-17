"""Tiny overfit experiment (page 11).

Trains the miniature 30,080-parameter NED model on one fixed synthetic
batch repeatedly to verify the model can learn from scratch.

This is NED's first controlled learning experiment. It is NOT full training:
it does not use the TinyStories dataset and it does not train the full
10-million-parameter model.

Usage:
    python -m ned.debug_overfit --device cpu --steps 500
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

from ned.config import TINY_CONFIG
from ned.model import NED

SEED = 42
LEARNING_RATE = 0.003
MAX_STEPS = 500
LOG_EVERY = 50
RUNS_DIR = Path("runs") / "debug_overfit"


def build_model(device):
    """Build the tiny model with dropout disabled (30,080 parameters)."""
    config = replace(TINY_CONFIG, dropout=0.0)
    model = NED(config).to(device)
    return model, config


def make_synthetic_batch(config, device):
    """Deterministic synthetic sequence of distinct token IDs.

    Uses context_length + 1 distinct tokens so the input and its
    next-token shifted target are both full context length.
    """
    seq_len = config.context_length
    # Distinct token IDs in [1, vocab_size); avoid 0 (<pad>).
    tokens = list(range(1, seq_len + 2))  # length = seq_len + 1
    assert max(tokens) < config.vocab_size, "token id out of vocabulary"
    input_ids = tokens[:seq_len]           # [1, 2, ..., 16]
    target_ids = tokens[1:seq_len + 1]     # [2, 3, ..., 17]
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    target_tensor = torch.tensor([target_ids], dtype=torch.long, device=device)
    return input_tensor, target_tensor, tokens


def gradient_norm(model) -> float:
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.detach().norm().item() ** 2
    return total ** 0.5


def parameter_vector(model) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def evaluate(model, input_tensor, target_tensor):
    """Run the model in eval mode; return logits, loss, accuracy."""
    model.eval()
    with torch.no_grad():
        logits, loss = model(input_tensor, targets=target_tensor)
        predicted = logits.argmax(dim=-1)
        accuracy = (predicted == target_tensor).float().mean().item()
    return logits, loss.item(), accuracy, predicted.squeeze(0).tolist()


def text_plot(values, width=50, height=12):
    """Simple text-based line chart (no external dependencies)."""
    n = len(values)
    if n == 0:
        return "no data"
    vmin, vmax = min(values), max(values)
    if vmax == vmin:
        vmax = vmin + 1.0
    grid = [[" " for _ in range(width)] for _ in range(height)]
    for i in range(width):
        idx = round(i * (n - 1) / (width - 1)) if width > 1 else 0
        v = values[idx]
        row = int((v - vmin) / (vmax - vmin) * (height - 1))
        row = min(max(row, 0), height - 1)
        grid[height - 1 - row][i] = "#"
    return "\n".join("".join(g) for g in grid)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiny overfit experiment (page 11)")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    parser.add_argument("--steps", type=int, default=MAX_STEPS)
    args = parser.parse_args()

    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS unavailable on this machine. Use --device cpu.")
    steps = max(1, min(args.steps, MAX_STEPS))

    torch.manual_seed(SEED)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    model, config = build_model(device)
    input_tensor, target_tensor, tokens = make_synthetic_batch(config, device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_params == TINY_CONFIG.parameter_count() == 30_080, n_params

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )

    # ---- Initial evaluation (before any training) ----
    init_logits, init_loss, init_acc, init_predicted = evaluate(
        model, input_tensor, target_tensor
    )
    param_init = parameter_vector(model).clone()

    history = {
        "step": [],
        "loss": [],
        "accuracy": [],
        "grad_norm": [],
        "update_norm": [],
    }

    start_time = time.time()
    finite_grads_always = True

    model.train()
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        logits, loss = model(input_tensor, targets=target_tensor)
        loss.backward()

        # Check gradients are finite after this backward pass.
        step_finite = all(
            torch.isfinite(p.grad).all()
            for p in model.parameters()
            if p.grad is not None
        )
        if not step_finite:
            finite_grads_always = False

        grad_n = gradient_norm(model)

        param_before = parameter_vector(model).clone()
        optimizer.step()
        param_after = parameter_vector(model)
        update_n = (param_after - param_before).norm().item()

        with torch.no_grad():
            acc = (logits.argmax(dim=-1) == target_tensor).float().mean().item()

        history["step"].append(step)
        history["loss"].append(loss.item())
        history["accuracy"].append(acc)
        history["grad_norm"].append(grad_n)
        history["update_norm"].append(update_n)

        if step % LOG_EVERY == 0 or step == 1:
            print(
                f"step {step:4d} | loss {loss.item():.6f} | "
                f"acc {acc:.4f} | grad_norm {grad_n:.6f} | update_norm {update_n:.6f}"
            )

    elapsed = time.time() - start_time

    # ---- Final evaluation (after training) ----
    final_logits, final_loss, final_acc, final_predicted = evaluate(
        model, input_tensor, target_tensor
    )
    param_final = parameter_vector(model)
    param_change_norm = (param_final - param_init).norm().item()

    # ---- Save and reload the tiny model weights ----
    weights_path = RUNS_DIR / "tiny_model.pt"
    torch.save(model.state_dict(), weights_path)

    reload_model, _ = build_model(device)
    reload_model.load_state_dict(torch.load(weights_path, map_location=device))
    reload_model.eval()
    with torch.no_grad():
        reload_logits, reload_loss, reload_acc, _ = evaluate(
            reload_model, input_tensor, target_tensor
        )
    logits_match = torch.allclose(
        final_logits, reload_logits, atol=1e-5, rtol=1e-5
    )

    # ---- Structured report ----
    print("\n" + "=" * 60)
    print("TINY OVERFIT EXPERIMENT REPORT (page 11)")
    print("=" * 60)
    print(f"Device        : {device}")
    print(f"Steps         : {steps} (max {MAX_STEPS})")
    print(f"Seed          : {SEED}")
    print(f"Optimizer     : AdamW lr={LEARNING_RATE}, weight_decay=0.0")
    print(f"Dropout       : 0.0")
    print(f"Parameters    : {n_params:,} (tiny model)")
    print(f"Elapsed time  : {elapsed:.3f} s")

    print("\nData (one fixed synthetic batch):")
    print(f"  Input tokens  : {input_tensor.squeeze(0).tolist()}")
    print(f"  Target tokens : {target_tensor.squeeze(0).tolist()}")
    print(f"  Shift check   : x[:,1:] == y[:,:-1] -> "
          f"{torch.equal(input_tensor[:, 1:], target_tensor[:, :-1])}")

    print("\nBefore training:")
    print(f"  Loss       : {init_loss:.6f}")
    print(f"  Accuracy   : {init_acc:.4f}")
    print(f"  Predicted  : {init_predicted}")

    print("\nLoss progression (every 50 steps):")
    for i in range(len(history["step"])):
        step = history["step"][i]
        if step % LOG_EVERY == 0 or step == 1:
            print(
                f"  step {step:4d} | loss {history['loss'][i]:.6f} | "
                f"acc {history['accuracy'][i]:.4f}"
            )

    print("\nAfter training:")
    print(f"  Loss       : {final_loss:.6f}")
    print(f"  Accuracy   : {final_acc:.4f}")
    print(f"  Predicted  : {final_predicted}")
    print(f"  Target     : {target_tensor.squeeze(0).tolist()}")

    print("\nGradients:")
    print(f"  Finite throughout : {finite_grads_always}")
    print(f"  Initial grad norm : {history['grad_norm'][0]:.6f}")
    print(f"  Final grad norm   : {history['grad_norm'][-1]:.6f}")
    print(f"  Max grad norm     : {max(history['grad_norm']):.6f}")

    print("\nParameter updates:")
    print(f"  Total param change norm : {param_change_norm:.6f}")
    print(f"  Weights changed           : {param_change_norm > 0}")

    print("\nSave / reload:")
    print(f"  Weights saved to : {weights_path}")
    print(f"  Reloaded logits match : {logits_match}")

    print("\nCurves:")
    print("  Loss curve:")
    print(text_plot(history["loss"]))
    print("  Accuracy curve:")
    print(text_plot(history["accuracy"]))

    # ---- Acceptance criteria ----
    print("\nAcceptance criteria:")
    checks = {
        "Final loss < 0.1": final_loss < 0.1,
        "Nearly 100% accuracy": final_acc >= 0.99,
        "Finite gradients throughout": finite_grads_always,
        "Weights changed": param_change_norm > 0,
        "Correct target shift": torch.equal(
            input_tensor[:, 1:], target_tensor[:, :-1]
        ),
        "Reloaded logits match": logits_match,
    }
    all_pass = True
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        all_pass = all_pass and ok

    # ---- Persist artifacts ----
    report = {
        "config": {
            "device": device,
            "steps": steps,
            "seed": SEED,
            "learning_rate": LEARNING_RATE,
            "weight_decay": 0.0,
            "dropout": 0.0,
            "parameters": n_params,
        },
        "data": {
            "input_tokens": input_tensor.squeeze(0).tolist(),
            "target_tokens": target_tensor.squeeze(0).tolist(),
            "shift_ok": bool(torch.equal(input_tensor[:, 1:], target_tensor[:, :-1])),
        },
        "initial": {
            "loss": init_loss,
            "accuracy": init_acc,
            "predicted": init_predicted,
        },
        "final": {
            "loss": final_loss,
            "accuracy": final_acc,
            "predicted": final_predicted,
            "target": target_tensor.squeeze(0).tolist(),
        },
        "gradients": {
            "finite_throughout": bool(finite_grads_always),
            "initial_norm": history["grad_norm"][0],
            "final_norm": history["grad_norm"][-1],
            "max_norm": max(history["grad_norm"]),
        },
        "updates": {
            "total_param_change_norm": param_change_norm,
            "weights_changed": bool(param_change_norm > 0),
        },
        "timing": {"elapsed_seconds": elapsed},
        "save_reload": {
            "weights_path": str(weights_path),
            "reloaded_logits_match": bool(logits_match),
        },
        "history": history,
        "acceptance": checks,
        "all_pass": bool(all_pass),
    }
    with open(RUNS_DIR / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with open(RUNS_DIR / "loss_curve.txt", "w", encoding="utf-8") as f:
        f.write(text_plot(history["loss"]) + "\n")
    with open(RUNS_DIR / "accuracy_curve.txt", "w", encoding="utf-8") as f:
        f.write(text_plot(history["accuracy"]) + "\n")

    print(f"\nArtifacts saved in {RUNS_DIR}/")
    if not all_pass:
        raise SystemExit("One or more acceptance criteria failed.")


if __name__ == "__main__":
    main()
