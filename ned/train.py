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

    # Checkpointing
    save_every: int = 10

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


def sync_device(device: torch.device) -> None:
    """Synchronize the device for accurate timing boundaries.

    MPS and CUDA operations are asynchronous; synchronizing ensures that
    all kernels have completed before measuring elapsed time. CPU is
    synchronous by default, so this is a no-op there.
    """
    if device.type == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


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
# Performance measurement (page 14)
# ---------------------------------------------------------------------------


class PerformanceMonitor:
    """Tracks training performance metrics for page 14 reporting.

    Excludes the first ``warmup_updates`` from throughput measurement so
    that GPU/MPS warm-up and initial allocation overhead do not skew the
    numbers. Device synchronization is performed at measurement boundaries
    so that asynchronous MPS/CUDA kernels are accounted for.

    Timing categories:

    * ``full_update_seconds``: entire optimizer update, from before the
      first microbatch is loaded through ``optimizer.step()`` completion.
      Includes data loading, device transfers, forward, loss, backward,
      gradient accumulation, clipping, and the optimizer update.
    * ``optimizer_only_seconds``: just the ``optimizer.step()`` call.
    * ``validation_seconds``: time spent in validation (excluded from
      training throughput).
    * ``checkpoint_seconds``: time spent writing checkpoints (excluded
      from training throughput).
    * ``wall_seconds``: total end-to-end wall-clock time for the run.

    Throughput metrics:

    * ``full_training_tokens_per_second``: tokens / full_update_seconds
      (steady state, warmup excluded).
    * ``end_to_end_tokens_per_second``: tokens / wall_seconds.
    """

    def __init__(self, device: torch.device, warmup_updates: int = 10) -> None:
        self.device = device
        self.warmup_updates = warmup_updates

        # Full update timing: (update_number, seconds, tokens)
        self.update_times: list[tuple[int, float, int]] = []
        # Optimizer-only timing: (update_number, seconds)
        self.optimizer_only_times: list[tuple[int, float]] = []
        # Validation timing: list of seconds
        self.validation_times: list[float] = []
        # Checkpoint timing: (seconds, path_str, size_bytes)
        self.checkpoint_times: list[tuple[float, str, int]] = []
        # Wall clock
        self.total_start: float | None = None
        self.total_end: float | None = None
        # Max observed allocated memory (MPS only)
        self.max_allocated_mb: float = 0.0

    # -- training timing ----------------------------------------------------
    def start_training(self) -> None:
        self.total_start = time.perf_counter()

    def end_training(self) -> None:
        self.total_end = time.perf_counter()

    def record_update(
        self,
        update: int,
        full_update_seconds: float,
        tokens: int,
        optimizer_only_seconds: float | None = None,
    ) -> None:
        """Record one optimizer update's timing (excludes warmup updates).

        ``full_update_seconds`` covers the entire update cycle from before
        the first microbatch is loaded through ``optimizer.step()``.
        """
        if update > self.warmup_updates:
            self.update_times.append((update, full_update_seconds, tokens))
            if optimizer_only_seconds is not None:
                self.optimizer_only_times.append((update, optimizer_only_seconds))

    def observe_memory(self) -> None:
        """Record the current MPS allocated memory as a peak candidate."""
        if self.device.type == "mps" and torch.backends.mps.is_available():
            try:
                mb = torch.mps.current_allocated_memory() / (1024 * 1024)
                self.max_allocated_mb = max(self.max_allocated_mb, mb)
            except Exception:
                pass

    # -- validation timing --------------------------------------------------
    def record_validation(self, seconds: float) -> None:
        self.validation_times.append(seconds)

    # -- checkpoint timing --------------------------------------------------
    def record_checkpoint(self, seconds: float, path: Path) -> None:
        size = path.stat().st_size if path.exists() else 0
        self.checkpoint_times.append((seconds, str(path), size))

    # -- derived metrics ----------------------------------------------------
    def measured_tokens(self) -> int:
        return sum(tokens for _, _, tokens in self.update_times)

    def measured_full_update_seconds(self) -> float:
        return sum(seconds for _, seconds, _ in self.update_times)

    def measured_optimizer_only_seconds(self) -> float:
        return sum(seconds for _, seconds in self.optimizer_only_times)

    def full_training_tokens_per_second(self) -> float:
        """Steady-state throughput: tokens / full update time (warmup excluded)."""
        total_time = self.measured_full_update_seconds()
        if total_time <= 0:
            return 0.0
        return self.measured_tokens() / total_time

    def end_to_end_tokens_per_second(self) -> float:
        """End-to-end throughput: tokens / total wall-clock time."""
        wall = self.total_wall_seconds()
        if wall <= 0:
            return 0.0
        # Count all tokens processed, including warmup updates.
        n_updates = len(self.update_times) + self.warmup_updates
        return n_updates * self.update_times[0][2] / wall if self.update_times else 0.0

    def avg_full_update_seconds(self) -> float:
        times = [seconds for _, seconds, _ in self.update_times]
        return sum(times) / len(times) if times else 0.0

    def avg_optimizer_only_seconds(self) -> float:
        times = [seconds for _, seconds in self.optimizer_only_times]
        return sum(times) / len(times) if times else 0.0

    def avg_validation_seconds(self) -> float:
        return sum(self.validation_times) / len(self.validation_times) if self.validation_times else 0.0

    def total_validation_seconds(self) -> float:
        return sum(self.validation_times)

    def avg_checkpoint_seconds(self) -> float:
        times = [seconds for seconds, _, _ in self.checkpoint_times]
        return sum(times) / len(times) if times else 0.0

    def total_checkpoint_seconds(self) -> float:
        return sum(seconds for seconds, _, _ in self.checkpoint_times)

    def total_wall_seconds(self) -> float:
        if self.total_start is None or self.total_end is None:
            return 0.0
        return self.total_end - self.total_start

    def unaccounted_seconds(self) -> float:
        """Time not explained by full updates, validation, or checkpoints."""
        wall = self.total_wall_seconds()
        accounted = (
            self.measured_full_update_seconds()
            + self.total_validation_seconds()
            + self.total_checkpoint_seconds()
        )
        return max(0.0, wall - accounted)

    def checkpoint_sizes(self) -> dict[str, int]:
        return {path: size for _, path, size in self.checkpoint_times}

    def mps_memory_stats(self) -> dict[str, Any]:
        """Return MPS memory statistics.

        None of these are labeled as "peak" unless the API explicitly
        supports peak tracking. ``max_observed_allocated_mb`` is the
        maximum value observed via periodic sampling during training.
        """
        if self.device.type != "mps" or not torch.backends.mps.is_available():
            return {}
        try:
            return {
                "current_allocated_mb": torch.mps.current_allocated_memory() / (1024 * 1024),
                "driver_allocated_mb": torch.mps.driver_allocated_memory() / (1024 * 1024),
                "recommended_max_mb": torch.mps.recommended_max_memory() / (1024 * 1024),
                "max_observed_allocated_mb": self.max_allocated_mb,
            }
        except Exception as exc:  # pragma: no cover - best effort
            return {"error": str(exc)}

    def report(self, config: TrainConfig, model: torch.nn.Module) -> dict[str, Any]:
        """Build a structured performance report dictionary."""
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return {
            "device": str(self.device),
            "torch_version": torch.__version__,
            "git_revision": git_revision(),
            "model_variant": config.model_variant,
            "trainable_parameters": n_params,
            "microbatch_size": config.microbatch_size,
            "context_length": config.resolved_context_length,
            "gradient_accumulation": config.gradient_accumulation,
            "tokens_per_update": config.tokens_per_update,
            "warmup_updates_excluded": self.warmup_updates,
            "updates_measured": len(self.update_times),
            "measured_tokens": self.measured_tokens(),
            "full_training_tokens_per_second": self.full_training_tokens_per_second(),
            "end_to_end_tokens_per_second": self.end_to_end_tokens_per_second(),
            "avg_full_update_seconds": self.avg_full_update_seconds(),
            "avg_optimizer_only_seconds": self.avg_optimizer_only_seconds(),
            "total_wall_seconds": self.total_wall_seconds(),
            "validation_count": len(self.validation_times),
            "avg_validation_seconds": self.avg_validation_seconds(),
            "total_validation_seconds": self.total_validation_seconds(),
            "checkpoint_count": len(self.checkpoint_times),
            "avg_checkpoint_seconds": self.avg_checkpoint_seconds(),
            "total_checkpoint_seconds": self.total_checkpoint_seconds(),
            "unaccounted_seconds": self.unaccounted_seconds(),
            "checkpoint_sizes_bytes": self.checkpoint_sizes(),
            "mps_memory": self.mps_memory_stats(),
        }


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

        # Performance monitor (page 14)
        self.perf = PerformanceMonitor(self.device, warmup_updates=10)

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

        # Learning-rate scheduler.
        # total_updates is always max_updates (the planned total), not stop_after,
        # so the learning-rate schedule is identical whether or not a run is
        # interrupted early. A resumed run continues the same schedule.
        total_updates = config.max_updates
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

        # Fixed validation batches: same windows at every evaluation,
        # independent of the training sampler RNG.
        self.val_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._precompute_validation_batches(config)

        # Training state
        self.update_count = 0
        self.best_val_loss = float("inf")
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.last_path = self.run_dir / "last.pt"
        self.best_path = self.run_dir / "best.pt"

        # Track max observed allocated memory
        self._max_allocated_mb = 0.0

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

    def _precompute_validation_batches(self, config: TrainConfig) -> None:
        """Pre-compute fixed validation batches for consistent evaluation.

        Uses evenly spaced start positions across the validation split so
        the same windows are evaluated at every checkpoint. Tensors are
        moved to the training device once. The training sampler RNG is
        not consumed.
        """
        stream = self.sampler._stream("valid")
        context = config.resolved_context_length
        total_tokens = len(stream)
        num_batches = 20
        if total_tokens <= context:
            # Not enough tokens for even one window; use what we have.
            starts = [0]
        else:
            last_start = total_tokens - context - 1
            starts = [
                int(round(i * last_start / (num_batches - 1)))
                if num_batches > 1
                else 0
                for i in range(num_batches)
            ]
            # De-duplicate while preserving order.
            seen = set()
            unique_starts = []
            for s in starts:
                if s not in seen:
                    seen.add(s)
                    unique_starts.append(s)
            starts = unique_starts

        self.val_batches = []
        for start in starts:
            x, y = self.sampler.batch_at("valid", [start])
            x = x.to(self.device)
            y = y.to(self.device)
            self.val_batches.append((x, y))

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
        sync_device(self.device)
        start = time.perf_counter()
        atomic_save(self._checkpoint_dict(), self.last_path)
        sync_device(self.device)
        self.perf.record_checkpoint(time.perf_counter() - start, self.last_path)

    def save_best(self, val_loss: float) -> None:
        """Atomically save the best checkpoint if this is the best so far."""
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            sync_device(self.device)
            start = time.perf_counter()
            atomic_save(self._checkpoint_dict(), self.best_path)
            sync_device(self.device)
            self.perf.record_checkpoint(time.perf_counter() - start, self.best_path)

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

        # Dataset splits must match (prevents resuming on different data)
        saved_split_hashes = checkpoint.get("dataset_split_hashes")
        if saved_split_hashes is not None:
            current_hashes = dataset_split_hashes(Path(self.config.data_dir))
            if current_hashes is not None:
                for split in ("train", "valid", "test"):
                    saved = saved_split_hashes.get(split)
                    current = current_hashes.get(split)
                    if saved != current:
                        raise ValueError(
                            f"Dataset split hash mismatch on {split}: "
                            f"saved {saved[:16] if saved else 'missing'}... vs "
                            f"current {current[:16] if current else 'missing'}..."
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
        """Evaluate on fixed validation batches with token-weighted average loss.

        Uses the same pre-computed windows at every evaluation. Returns the
        token-weighted average cross-entropy loss across all validation
        batches. Does not consume the training sampler RNG.
        """
        sync_device(self.device)
        start = time.perf_counter()
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        with torch.no_grad():
            for x, y in self.val_batches:
                loss = self._compute_loss(x, y)
                # Cross-entropy returns mean loss per token; weight by
                # number of target tokens for a token-weighted average.
                batch_tokens = y.numel()
                total_loss += loss.item() * batch_tokens
                total_tokens += batch_tokens
        sync_device(self.device)
        val_seconds = time.perf_counter() - start
        self.model.train()
        self.perf.record_validation(val_seconds)
        self.perf.observe_memory()
        return total_loss / total_tokens if total_tokens > 0 else float("nan")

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
        """Run the training loop with gradient accumulation.

        Times the entire optimizer update cycle: from before the first
        microbatch is loaded through ``optimizer.step()`` completion.
        Includes data loading, device transfers, forward, loss, backward,
        gradient accumulation, clipping, and the optimizer update.
        """
        max_updates = (
            self.config.stop_after
            if self.config.stop_after is not None
            else self.config.max_updates
        )

        print(f"Training on {self.device}")
        print(f"Model: {self.config.model_variant} ({sum(p.numel() for p in self.model.parameters() if p.requires_grad):,} params)")
        print(f"Max updates: {max_updates}, tokens/update: {self.config.tokens_per_update}")
        print(f"Save checkpoint every: {self.config.save_every} updates")
        print(f"Starting at update {self.update_count}")

        # Validation before training (update 0).
        if self.update_count == 0:
            val_loss = self._validate(0)
            print(f"Validation update   0: val_loss {val_loss:.6f}")
            self._log_metrics(
                {
                    "update": 0,
                    "val_loss": val_loss,
                    "event": "validation",
                }
            )
            self.best_val_loss = val_loss
            self.save_best(val_loss)

        self.perf.start_training()

        while self.update_count < max_updates:
            update = self.update_count
            lr = self.lr_scheduler.step(update)

            # --- Time the full update cycle ---------------------------
            sync_device(self.device)
            update_start = time.perf_counter()

            # Gradient accumulation over microbatches
            self.optimizer.zero_grad(set_to_none=True)
            micro_losses: list[float] = []

            for _micro in range(self.config.gradient_accumulation):
                x, y = self.sampler.train_batch(self.config.microbatch_size)
                x = x.to(self.device)
                y = y.to(self.device)
                loss = self._compute_loss(x, y)
                (loss / self.config.gradient_accumulation).backward()
                # Detach the scalar for logging without breaking the graph.
                micro_losses.append(loss.detach())

            # Nonfinite loss detection
            mean_loss = sum(micro_losses) / len(micro_losses)
            mean_loss_value = mean_loss.item()
            if not math.isfinite(mean_loss_value):
                raise FloatingPointError(f"Nonfinite loss at update {update}: {mean_loss_value}")

            # Gradient clipping
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            grad_norm_value = grad_norm.item()
            if not math.isfinite(grad_norm_value):
                raise FloatingPointError(f"Nonfinite gradient norm at update {update}")

            # Optimizer-only timing (optional, nested inside full timing)
            sync_device(self.device)
            opt_start = time.perf_counter()
            self.optimizer.step()
            sync_device(self.device)
            optimizer_only_seconds = time.perf_counter() - opt_start

            sync_device(self.device)
            full_update_seconds = time.perf_counter() - update_start

            self.update_count += 1

            # Record timing (excludes warmup updates)
            self.perf.record_update(
                self.update_count,
                full_update_seconds,
                self.config.tokens_per_update,
                optimizer_only_seconds=optimizer_only_seconds,
            )
            self.perf.observe_memory()

            # Log metrics
            record = {
                "update": self.update_count,
                "lr": lr,
                "loss": mean_loss_value,
                "grad_norm": grad_norm_value,
                "tokens": self.update_count * self.config.tokens_per_update,
                "elapsed": time.perf_counter() - self.perf.total_start,
            }
            self._log_metrics(record)

            # Print progress
            if self.update_count % 10 == 0 or self.update_count == 1:
                print(
                    f"update {self.update_count:5d} | "
                    f"lr {lr:.6f} | "
                    f"loss {mean_loss_value:.6f} | "
                    f"grad {grad_norm_value:.4f}"
                )

            # Validation at fixed intervals (not duplicating final update)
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

            # Save last checkpoint at configured frequency
            if self.update_count % self.config.save_every == 0:
                self.save_last()

            # Check stop-after
            if self.config.stop_after is not None and self.update_count >= self.config.stop_after:
                break

        # Final validation (skip if we just validated at this update)
        last_val_update = (self.update_count // self.config.val_every) * self.config.val_every
        if last_val_update != self.update_count:
            final_val = self._validate(0)
            print(f"\nFinal validation: val_loss {final_val:.6f}")
            self._log_metrics(
                {
                    "update": self.update_count,
                    "val_loss": final_val,
                    "event": "validation",
                }
            )
            self.save_best(final_val)
        else:
            final_val = self.best_val_loss

        print(f"\nTraining complete. Best validation loss: {final_val:.6f}")
        self.save_last()

        self.perf.end_training()
        self._print_performance_report()

    def _print_performance_report(self) -> None:
        """Print and save the page 14 performance report."""
        report = self.perf.report(self.config, self.model)

        print("\n" + "=" * 60)
        print("PERFORMANCE REPORT (page 14)")
        print("=" * 60)
        print(f"Device            : {report['device']}")
        print(f"PyTorch version   : {report['torch_version']}")
        print(f"Git revision      : {report['git_revision']}")
        print(f"Model variant     : {report['model_variant']}")
        print(f"Trainable params  : {report['trainable_parameters']:,}")
        print(f"Microbatch size   : {report['microbatch_size']}")
        print(f"Context length    : {report['context_length']}")
        print(f"Grad accumulation : {report['gradient_accumulation']}")
        print(f"Tokens/update     : {report['tokens_per_update']:,}")
        print(f"Warmup excluded   : {report['warmup_updates_excluded']} updates")
        print(f"Updates measured  : {report['updates_measured']}")
        print(f"Measured tokens   : {report['measured_tokens']:,}")
        print(f"Full training tok/sec : {report['full_training_tokens_per_second']:.2f}")
        print(f"End-to-end tok/sec        : {report['end_to_end_tokens_per_second']:.2f}")
        print(f"Avg full update sec   : {report['avg_full_update_seconds']:.4f}")
        print(f"Avg optimizer-only sec  : {report['avg_optimizer_only_seconds']:.4f}")
        print(f"Total wall sec        : {report['total_wall_seconds']:.2f}")
        print(f"Unaccounted sec       : {report['unaccounted_seconds']:.2f}")
        print(f"Validations           : {report['validation_count']}")
        print(f"Avg val sec           : {report['avg_validation_seconds']:.4f}")
        print(f"Total val sec         : {report['total_validation_seconds']:.2f}")
        print(f"Checkpoints           : {report['checkpoint_count']}")
        print(f"Avg ckpt sec          : {report['avg_checkpoint_seconds']:.4f}")
        print(f"Total ckpt sec        : {report['total_checkpoint_seconds']:.2f}")
        print(f"Checkpoint sizes      : {report['checkpoint_sizes_bytes']}")
        mem = report["mps_memory"]
        if mem:
            print(f"MPS current allocated MB : {mem.get('current_allocated_mb', 0):.1f}")
            print(f"MPS driver allocated MB  : {mem.get('driver_allocated_mb', 0):.1f}")
            print(f"MPS recommended max MB   : {mem.get('recommended_max_mb', 0):.1f}")
            print(f"MPS max observed alloc MB: {mem.get('max_observed_allocated_mb', 0):.1f}")
        print("=" * 60)

        # Save structured report
        report_path = self.run_dir / "performance_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Report saved to   : {report_path}")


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
    parser.add_argument(
        "--save-every", type=int, default=10,
        help="Save last checkpoint every N updates",
    )
    parser.add_argument(
        "--data-dir", default="data",
        help="Data directory for tokenizer and encoded splits",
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
        save_every=args.save_every,
        data_dir=args.data_dir,
    )

    trainer = Trainer(config, Path(args.run_dir), resume=args.resume)
    trainer.train()


if __name__ == "__main__":
    main()
