"""Training engine and checkpoint recovery for NED (pages 12-13).

Implements the full training loop described in the field guide:

- AdamW optimizer with weight decay excluded from biases and LayerNorm.
- Linear warmup (5% of updates, minimum one) then cosine decay to 10%.
- Gradient accumulation: 8 microbatches of 2 x 256 tokens = 4096 tokens/update.
- Global gradient clipping at 1.0.
- Float32 precision, automatic MPS/CPU selection, seed 42.
- Validation every 50 updates and at the end.
- JSONL training metrics, nonfinite loss/gradient detection.
- Atomic last.pt and best.pt checkpoints with full resume state.
- Protection against accidental run overwrites.
- --resume and --stop-after CLI options.

This module does not start any long training run on import. Training only
happens when run as a script or when the Trainer is explicitly invoked.
"""

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ned.config import NEDConfig, TINY_CONFIG
from ned.data import BatchSampler
from ned.model import NED
from ned.tokenize import load_tokenizer


# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainConfig:
    """Hyper-parameters for the training run (pages 12-13)."""

    # Model selection
    model_variant: str = "tiny"  # "tiny" or "full"

    # Optimizer (AdamW)
    peak_lr: float = 0.0003
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.1

    # Batch / accumulation
    microbatch_size: int = 2
    context_length: int | None = None  # resolved from model_config if None
    gradient_accumulation: int = 8
    # 2 * 256 * 8 = 4096 target tokens per optimizer update

    # Learning-rate schedule
    warmup_fraction: float = 0.05
    min_lr_fraction: float = 0.1

    # Gradient clipping
    grad_clip: float = 1.0

    # Precision / device / seed
    dtype: str = "float32"
    seed: int = 42
    device: str = "auto"  # "auto", "cpu", "mps"

    # Validation / logging
    val_every: int = 50

    # Data
    data_dir: str = "data"

    # Run control
    max_updates: int = 100
    run_dir: str = "runs/debug_train"
    run_name: str | None = None

    # Resume
    resume: str | None = None
    stop_after: int | None = None

    @property
    def tokens_per_update(self) -> int:
        return self.microbatch_size * self.resolved_context_length * self.gradient_accumulation

    @property
    def model_config(self) -> NEDConfig:
        if self.model_variant == "tiny":
            return TINY_CONFIG
        if self.model_variant == "full":
            return NEDConfig()
        raise ValueError(f"Unknown model variant: {self.model_variant!r}")

    @property
    def resolved_context_length(self) -> int:
        return self.context_length if self.context_length is not None else self.model_config.context_length


# ---------------------------------------------------------------------------
# Learning-rate schedule
# ---------------------------------------------------------------------------


class LearningRateScheduler:
    """Linear warmup then cosine decay to a minimum fraction of peak LR.

    warmup_steps = max(1, 5% of total_updates). During warmup the LR rises
    linearly from 0 to peak_lr. After warmup it decays along a cosine curve
    from peak_lr down to min_lr_fraction * peak_lr.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        peak_lr: float,
        total_updates: int,
        warmup_fraction: float = 0.05,
        min_lr_fraction: float = 0.1,
    ) -> None:
        self.optimizer = optimizer
        self.peak_lr = peak_lr
        self.total_updates = max(1, total_updates)
        self.warmup_steps = max(1, int(self.total_updates * warmup_fraction))
        self.min_lr = peak_lr * min_lr_fraction
        self.current_update = 0

    def get_lr(self, update: int) -> float:
        """LR for a given 0-based update index."""
        if update < self.warmup_steps:
            return self.peak_lr * (update + 1) / self.warmup_steps
        progress = (update - self.warmup_steps) / max(1, self.total_updates - self.warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.peak_lr - self.min_lr) * cosine

    def step(self, update: int) -> float:
        """Set the optimizer LR for the given update and return it.

        ``update`` is the 0-based index of the update being performed.
        ``current_update`` is set to the number of completed updates
        (update + 1) after the step.
        """
        lr = self.get_lr(update)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        self.current_update = update + 1
        return lr

    def state_dict(self) -> dict[str, Any]:
        return {
            "peak_lr": self.peak_lr,
            "total_updates": self.total_updates,
            "warmup_steps": self.warmup_steps,
            "min_lr": self.min_lr,
            "current_update": self.current_update,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.peak_lr = state["peak_lr"]
        self.total_updates = state["total_updates"]
        self.warmup_steps = state["warmup_steps"]
        self.min_lr = state["min_lr"]
        self.current_update = state["current_update"]


# ---------------------------------------------------------------------------
# Optimizer parameter groups (weight decay exclusions)
# ---------------------------------------------------------------------------


def no_weight_decay_names() -> tuple[str, ...]:
    """Parameter name substrings that are excluded from weight decay.

    Biases and LayerNorm parameters (both weight and bias) do not receive
    weight decay. This matches the standard Transformer practice.
    """
    return ("bias", "ln1", "ln2", "ln_f")


def get_param_groups(
    model: torch.nn.Module, weight_decay: float
) -> list[dict[str, Any]]:
    """Split parameters into decay and no-decay groups."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    no_decay_substrings = no_weight_decay_names()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(sub in name for sub in no_decay_substrings):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------


def select_device(requested: str = "auto") -> torch.device:
    """Select the device: MPS if available and requested, otherwise CPU."""
    if requested == "auto":
        requested = "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "mps" and not torch.backends.mps.is_available():
        print("MPS unavailable; falling back to CPU.")
        requested = "cpu"
    return torch.device(requested)


# ---------------------------------------------------------------------------
# Checkpoint utilities
# ---------------------------------------------------------------------------


def atomic_save(obj: Any, path: Path) -> None:
    """Save an object atomically: write to a temp file, then rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(obj, f)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def git_revision() -> str | None:
    """Return the short git revision, or None if not a git repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path.cwd(),
        )
        return result.stdout.strip()[:12]
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def dependency_versions() -> dict[str, str]:
    """Record versions of key dependencies."""
    versions: dict[str, str] = {}
    for mod in ("torch", "numpy", "tokenizers"):
        try:
            module = __import__(mod)
            versions[mod] = getattr(module, "__version__", "unknown")
        except ImportError:
            versions[mod] = "not installed"
    try:
        import sys as _sys

        versions["python"] = ".".join(
            str(x) for x in _sys.version_info[:3]
        )
    except Exception:
        versions["python"] = "unknown"
    return versions


def tokenizer_fingerprint(data_dir: Path) -> dict[str, Any] | None:
    """Read the tokenizer SHA-256 and vocab size from the metadata."""
    meta_path = data_dir / "tokenizer.meta.json"
    if not meta_path.exists():
        return None
    try:
        info = json.loads(meta_path.read_text(encoding="utf-8"))
        return {"sha256": info.get("sha256"), "vocab_size": info.get("vocab_size")}
    except (OSError, json.JSONDecodeError):
        return None


def dataset_split_hashes(data_dir: Path) -> dict[str, str] | None:
    """Read encoded split hashes from the manifest."""
    manifest_path = data_dir / "encoded" / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        hashes = {}
        for name, info in manifest.get("splits", {}).items():
            hashes[name] = info.get("sha256", "")
        return hashes
    except (OSError, json.JSONDecodeError):
        return None


# ---------------------------------------------------------------------------
# RNG state capture / restore
# ---------------------------------------------------------------------------


def capture_rng_states() -> dict[str, Any]:
    """Capture all RNG states for exact reproducibility."""
    states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.backends.mps.is_available():
        states["mps"] = torch.mps.get_rng_state()
    return states


def restore_rng_states(states: dict[str, Any]) -> None:
    """Restore all RNG states."""
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if "mps" in states and torch.backends.mps.is_available():
        torch.mps.set_rng_state(states["mps"])


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class Trainer:
    """Runs the training loop with gradient accumulation and checkpointing."""

    def __init__(
        self,
        config: TrainConfig,
        run_dir: Path,
        resume: bool = False,
    ) -> None:
        self.config = config
        self.device = select_device(config.device)
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Set seeds before model creation so weights are deterministic.
        self._seed_everything(config.seed)

        # Build model
        self.model = NED(config.model_config).to(self.device)
        self.model_config = config.model_config

        # Optimizer with weight-decay exclusions
        param_groups = get_param_groups(self.model, config.weight_decay)
        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=config.peak_lr,
            betas=config.betas,
        )

        # Learning-rate scheduler
        total_updates = config.stop_after if config.stop_after else config.max_updates
        self.lr_scheduler = LearningRateScheduler(
            self.optimizer,
            config.peak_lr,
            total_updates,
            config.warmup_fraction,
            config.min_lr_fraction,
        )

        # Data sampler
        self.sampler = BatchSampler(
            data_dir=Path(config.data_dir),
            context_length=config.resolved_context_length,
            seed=config.seed,
        )

        # Training state
        self.update_count = 0
        self.best_val_loss = float("inf")
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.last_path = self.run_dir / "last.pt"
        self.best_path = self.run_dir / "best.pt"

        # Resume if requested
        if resume:
            self._load_checkpoint(self.last_path)
            # The current config's total_updates overrides the checkpoint's,
            # so a resumed run can extend the schedule (e.g. 5 -> 10 updates).
            self.lr_scheduler.total_updates = total_updates
        elif self._is_run_occupied():
            raise RuntimeError(
                f"Run directory {self.run_dir} already contains checkpoints. "
                "Use --resume to continue or choose a different run directory."
            )

    # ------------------------------------------------------------------
    # Seeding
    # ------------------------------------------------------------------
    def _seed_everything(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if self.device.type == "mps":
            torch.mps.manual_seed(seed)

    # ------------------------------------------------------------------
    # Checkpoint save / load
    # ------------------------------------------------------------------
    def _checkpoint_dict(self) -> dict[str, Any]:
        return {
            "update_count": self.update_count,
            "best_val_loss": self.best_val_loss,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "lr_scheduler": self.lr_scheduler.state_dict(),
            "rng_states": capture_rng_states(),
            "sampler_rng_state": self.sampler.rng.bit_generator.state,
            "config": asdict(self.config),
            "model_config": asdict(self.model_config),
            "tokenizer_fingerprint": tokenizer_fingerprint(Path(self.config.data_dir)),
            "dataset_split_hashes": dataset_split_hashes(Path(self.config.data_dir)),
            "git_revision": git_revision(),
            "dependency_versions": dependency_versions(),
        }

    def save_last(self) -> None:
        """Atomically save the last checkpoint (always overwrites)."""
        atomic_save(self._checkpoint_dict(), self.last_path)

    def save_best(self, val_loss: float) -> None:
        """Atomically save the best checkpoint if this is the best so far."""
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            atomic_save(self._checkpoint_dict(), self.best_path)

    def _load_checkpoint(self, path: Path) -> None:
        """Load a checkpoint and restore all training state."""
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        # Compatibility checks
        self._check_compatibility(checkpoint)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
        self.update_count = checkpoint["update_count"]
        self.best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        restore_rng_states(checkpoint["rng_states"])
        # Restore the data sampler's RNG state so resumed training
        # produces identical batches.
        if "sampler_rng_state" in checkpoint:
            self.sampler.rng.bit_generator.state = checkpoint["sampler_rng_state"]

    def _check_compatibility(self, checkpoint: dict[str, Any]) -> None:
        """Reject corrupted or incompatible checkpoints."""
        required = {
            "model_state_dict",
            "optimizer_state_dict",
            "lr_scheduler",
            "update_count",
            "rng_states",
        }
        missing = required - set(checkpoint.keys())
        if missing:
            raise ValueError(f"Checkpoint missing required keys: {missing}")

        # Model config must match
        saved_config = checkpoint.get("model_config")
        if saved_config is not None:
            current = asdict(self.model_config)
            for key in (
                "vocab_size",
                "context_length",
                "width",
                "num_heads",
                "ffn_width",
                "num_blocks",
            ):
                if saved_config.get(key) != current.get(key):
                    raise ValueError(
                        f"Model config mismatch on {key}: "
                        f"saved {saved_config.get(key)} vs current {current.get(key)}"
                    )

    def _is_run_occupied(self) -> bool:
        """True if the run directory already contains a checkpoint."""
        return self.last_path.exists() or self.best_path.exists()

    # ------------------------------------------------------------------
    # Forward / loss
    # ------------------------------------------------------------------
    def _compute_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        logits, loss = self.model(x, targets=y)
        if loss is None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        return loss

    def _validate(self, val_index: int) -> float:
        """Run one validation batch and return the loss."""
        self.model.eval()
        with torch.no_grad():
            x, y = self.sampler.validation_batch(self.config.microbatch_size, index=val_index)
            x = x.to(self.device)
            y = y.to(self.device)
            loss = self._compute_loss(x, y)
        self.model.train()
        return loss.item()

    # ------------------------------------------------------------------
    # Metrics logging
    # ------------------------------------------------------------------
    def _log_metrics(self, record: dict[str, Any]) -> None:
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    def train(self) -> None:
        """Run the training loop with gradient accumulation."""
        start_time = time.time()
        max_updates = (
            self.config.stop_after
            if self.config.stop_after is not None
            else self.config.max_updates
        )

        print(f"Training on {self.device}")
        print(f"Model: {self.config.model_variant} ({sum(p.numel() for p in self.model.parameters() if p.requires_grad):,} params)")
        print(f"Max updates: {max_updates}, tokens/update: {self.config.tokens_per_update}")
        print(f"Starting at update {self.update_count}")

        while self.update_count < max_updates:
            update = self.update_count
            lr = self.lr_scheduler.step(update)

            # Gradient accumulation over microbatches
            self.optimizer.zero_grad(set_to_none=True)
            micro_losses: list[float] = []

            for micro in range(self.config.gradient_accumulation):
                x, y = self.sampler.train_batch(self.config.microbatch_size)
                x = x.to(self.device)
                y = y.to(self.device)
                loss = self._compute_loss(x, y)
                (loss / self.config.gradient_accumulation).backward()
                micro_losses.append(loss.item())

            # Nonfinite loss detection
            mean_loss = sum(micro_losses) / len(micro_losses)
            if not math.isfinite(mean_loss):
                raise FloatingPointError(f"Nonfinite loss at update {update}: {mean_loss}")

            # Gradient clipping
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f"Nonfinite gradient norm at update {update}")

            # Optimizer step
            self.optimizer.step()
            self.update_count += 1

            # Log metrics
            record = {
                "update": self.update_count,
                "lr": lr,
                "loss": mean_loss,
                "grad_norm": grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm,
                "tokens": self.update_count * self.config.tokens_per_update,
                "elapsed": time.time() - start_time,
            }
            self._log_metrics(record)

            # Print progress
            if self.update_count % 10 == 0 or self.update_count == 1:
                print(
                    f"update {self.update_count:5d} | "
                    f"lr {lr:.6f} | "
                    f"loss {mean_loss:.6f} | "
                    f"grad {grad_norm:.4f}"
                )

            # Validation
            if self.update_count % self.config.val_every == 0:
                val_loss = self._validate(self.update_count // self.config.val_every)
                record = {
                    "update": self.update_count,
                    "val_loss": val_loss,
                    "event": "validation",
                }
                self._log_metrics(record)
                print(f"  validation update {self.update_count}: val_loss {val_loss:.6f}")
                self.save_best(val_loss)

            # Save last checkpoint every update (atomic)
            self.save_last()

            # Check stop-after
            if self.config.stop_after is not None and self.update_count >= self.config.stop_after:
                break

        # Final validation
        final_val = self._validate(self.update_count // self.config.val_every + 1)
        print(f"\nTraining complete. Final validation loss: {final_val:.6f}")
        print(f"Best validation loss: {self.best_val_loss:.6f}")
        self.save_best(final_val)
        self.save_last()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NED training engine (pages 12-13)")
    parser.add_argument(
        "--device", default="auto", choices=("auto", "cpu", "mps"),
        help="Device to use for training",
    )
    parser.add_argument(
        "--config", default="tiny", choices=("tiny", "full"),
        help="Model variant: tiny (30K) or full (10M)",
    )
    parser.add_argument(
        "--updates", type=int, default=100,
        help="Maximum number of optimizer updates",
    )
    parser.add_argument(
        "--stop-after", type=int, default=None,
        help="Stop after this many optimizer updates (overrides --updates)",
    )
    parser.add_argument(
        "--run-dir", default="runs/debug_train",
        help="Directory for checkpoints and metrics",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from last.pt in the run directory",
    )
    parser.add_argument(
        "--val-every", type=int, default=50,
        help="Validate every N updates",
    )
    return parser


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()

    config = TrainConfig(
        model_variant=args.config,
        device=args.device,
        max_updates=args.updates,
        stop_after=args.stop_after,
        run_dir=args.run_dir,
        resume=args.resume,
        val_every=args.val_every,
    )

    trainer = Trainer(config, Path(args.run_dir), resume=args.resume)
    trainer.train()


if __name__ == "__main__":
    main()
