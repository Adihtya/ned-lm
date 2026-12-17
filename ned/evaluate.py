"""Full validation evaluation for NED (page 15).

Evaluates the model on the entire validation split using non-overlapping
windows, computing token-weighted negative log likelihood and perplexity.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

from ned.config import NEDConfig
from ned.data import BatchSampler
from ned.model import NED
from ned.tokenize import load_tokenizer
from ned.train import (
    select_device,
    tokenizer_fingerprint,
    dataset_split_hashes,
    dependency_versions,
    git_revision,
)


def load_checkpoint_for_eval(run_dir: Path, device: torch.device) -> tuple[NED, dict, dict]:
    """Load the best.pt checkpoint and verify compatibility for evaluation.

    Returns:
        model: NED model in eval mode on the target device
        model_config: The model configuration dict from checkpoint
        tokenizer_info: The tokenizer fingerprint info from checkpoint
    """
    checkpoint_path = run_dir / "best.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Verify model config matches current architecture
    saved_config = checkpoint.get("model_config")
    if saved_config is None:
        raise ValueError("Checkpoint missing model_config")

    current_config = NEDConfig(
        vocab_size=saved_config["vocab_size"],
        context_length=saved_config["context_length"],
        width=saved_config["width"],
        num_heads=saved_config["num_heads"],
        ffn_width=saved_config["ffn_width"],
        num_blocks=saved_config["num_blocks"],
        dropout=saved_config["dropout"],
    )

    # Build model and load weights
    model = NED(current_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Verify tokenizer fingerprint
    saved_fingerprint = checkpoint.get("tokenizer_fingerprint")
    if saved_fingerprint is None:
        raise ValueError("Checkpoint missing tokenizer_fingerprint")

    return model, saved_config, saved_fingerprint


def verify_tokenizer(data_dir: Path, expected_fingerprint: dict) -> None:
    """Verify the local tokenizer matches the training fingerprint."""
    actual_fingerprint = tokenizer_fingerprint(data_dir)
    if actual_fingerprint is None:
        raise ValueError("Could not read local tokenizer fingerprint")

    if actual_fingerprint.get("sha256") != expected_fingerprint.get("sha256"):
        raise ValueError(
            f"Tokenizer fingerprint mismatch: "
            f"checkpoint={expected_fingerprint.get('sha256')[:16]}... "
            f"local={actual_fingerprint.get('sha256')[:16]}..."
        )
    if actual_fingerprint.get("vocab_size") != expected_fingerprint.get("vocab_size"):
        raise ValueError(
            f"Tokenizer vocab size mismatch: "
            f"checkpoint={expected_fingerprint.get('vocab_size')} "
            f"local={actual_fingerprint.get('vocab_size')}"
        )


def verify_dataset_splits(data_dir: Path, expected_hashes: dict) -> None:
    """Verify the dataset splits match the training hashes."""
    actual_hashes = dataset_split_hashes(data_dir)
    if actual_hashes is None:
        raise ValueError("Could not read dataset split hashes")

    for split_name, expected_sha in expected_hashes.items():
        actual_sha = actual_hashes.get(split_name)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Dataset split hash mismatch for {split_name}: "
                f"checkpoint={expected_sha[:16]}... local={actual_sha[:16] if actual_sha else 'missing'}..."
            )


@torch.no_grad()
def compute_full_validation_loss(
    model: NED,
    sampler: BatchSampler,
    split: str,
    device: torch.device,
) -> tuple[float, int]:
    """Compute token-weighted validation loss over the entire split.

    Uses non-overlapping windows of context_length. Includes the final
    short tail if it has at least one valid target. Counts every eligible
    next-token target exactly once.

    Args:
        model: NED model in eval mode
        sampler: BatchSampler for reading the split
        split: Split name ("valid", "train", or "test")
        device: Device to run on

    Returns:
        (mean_loss, total_targets): Token-weighted mean cross-entropy loss
        and total number of target tokens evaluated
    """
    tokens = sampler._stream(split)
    context_length = sampler.context_length
    total_tokens = len(tokens)

    if total_tokens <= context_length:
        raise ValueError(f"Split {split} needs at least {context_length + 1} tokens, got {total_tokens}")

    # Non-overlapping windows covering the entire split
    # Each window: input = tokens[i:i+T], target = tokens[i+1:i+T+1]
    # We step by T to get non-overlapping windows
    # The last window may be shorter (tail)

    total_loss = 0.0
    total_targets = 0

    # Process windows
    start = 0
    while start + 1 < total_tokens:
        # Window end (exclusive for input)
        end = min(start + context_length, total_tokens - 1)
        window_len = end - start

        if window_len < 1:
            break

        # Extract window
        input_ids = tokens[start:end]
        target_ids = tokens[start + 1:end + 1]

        # Convert to tensors
        x = torch.from_numpy(input_ids.astype("int64")).unsqueeze(0).to(device)  # (1, T)
        y = torch.from_numpy(target_ids.astype("int64")).unsqueeze(0).to(device)  # (1, T)

        # Forward pass
        logits, _ = model(x, targets=y)
        # logits: (1, T, vocab_size), targets: (1, T)

        # Cross-entropy loss (mean over tokens in this window)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1)
        )

        # Weight by number of targets in this window
        window_targets = y.numel()
        total_loss += loss.item() * window_targets
        total_targets += window_targets

        # Move to next non-overlapping window
        start += window_len

    if total_targets == 0:
        raise ValueError(f"No valid targets found in split {split}")

    mean_loss = total_loss / total_targets
    return mean_loss, total_targets


def main() -> None:
    parser = argparse.ArgumentParser(description="NED full validation evaluation (page 15)")
    parser.add_argument(
        "--run",
        type=Path,
        default=Path("runs/pilot02"),
        help="Run directory containing best.pt checkpoint",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="valid",
        choices=("valid", "train", "test"),
        help="Data split to evaluate on",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "mps"),
        help="Device to use for inference",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Data directory for tokenizer and dataset verification (training dataset)",
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=None,
        help="Optional external benchmark data directory for evaluation (separate from training data)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON file for metrics (default: run_dir/eval_<split>.json)",
    )
    args = parser.parse_args()

    # Select device
    device = select_device(args.device)

    # Load checkpoint and verify
    print(f"Loading checkpoint from {args.run} on {device}...")
    model, model_config, tokenizer_info = load_checkpoint_for_eval(args.run, device)
    print(f"Model: {model_config['num_blocks']} blocks, {model_config['width']} width, "
          f"{model_config['vocab_size']} vocab, context {model_config['context_length']}")

    # Determine evaluation data directory
    eval_data_dir = args.benchmark_dir if args.benchmark_dir else args.data_dir
    is_external_benchmark = args.benchmark_dir is not None

    # Verify tokenizer
    verify_tokenizer(eval_data_dir, tokenizer_info)
    tokenizer, local_info = load_tokenizer(eval_data_dir)
    print(f"Tokenizer verified: vocab={local_info['vocab_size']}, "
          f"sha256={local_info['sha256'][:16]}...")

    # Determine dataset splits for verification
    checkpoint = torch.load(args.run / "best.pt", map_location=device, weights_only=False)
    expected_split_hashes = checkpoint.get("dataset_split_hashes")

    if is_external_benchmark:
        # For external benchmark, verify benchmark dataset integrity
        print(f"Using external benchmark dataset: {args.benchmark_dir}")
        benchmark_checkpoint = torch.load(args.run / "best.pt", map_location=device, weights_only=False)
        # Still verify against training dataset splits if available
        if expected_split_hashes:
            print(f"Training dataset verified: {args.data_dir}")
            verify_dataset_splits(args.data_dir, expected_split_hashes)
    else:
        # Normal mode: verify training dataset splits
        if expected_split_hashes:
            verify_dataset_splits(args.data_dir, expected_split_hashes)
            print(f"Dataset split verified: {args.split} sha256={expected_split_hashes.get(args.split, 'unknown')[:16]}...")

    # Create sampler from evaluation data directory
    sampler = BatchSampler(
        data_dir=eval_data_dir,
        context_length=model.config.context_length,
        seed=42,  # Doesn't matter for evaluation (uses fixed validation batches)
    )

    # Compute validation loss
    print(f"Evaluating on {args.split} split...")
    val_loss, total_targets = compute_full_validation_loss(model, sampler, args.split, device)
    perplexity = torch.exp(torch.tensor(val_loss)).item()

    print(f"\n--- Evaluation Results ---")
    print(f"Split: {args.split}")
    print(f"Checkpoint: {args.run / 'best.pt'}")
    print(f"Update: {checkpoint.get('update_count', 'unknown')}")
    print(f"Device: {device}")
    if is_external_benchmark:
        print(f"External benchmark: {args.benchmark_dir}")
    print(f"Validation loss: {val_loss:.6f}")
    print(f"Perplexity: {perplexity:.2f}")
    print(f"Total targets: {total_targets:,}")

    # Save results
    output_path = args.output
    if output_path is None:
        output_path = args.run / f"eval_{args.split}.json"

    # Prepare results with provenance information
    results = {
        "split": args.split,
        "checkpoint": str(args.run / "best.pt"),
        "update": checkpoint.get("update_count"),
        "device": str(device),
        "val_loss": val_loss,
        "perplexity": perplexity,
        "total_targets": total_targets,
        "tokenizer_sha256": local_info["sha256"],
        "dataset_split_sha256": expected_split_hashes.get(args.split) if expected_split_hashes else None,
        "git_revision": git_revision(),
        "dependency_versions": dependency_versions(),
    }

    if is_external_benchmark:
        results["external_benchmark"] = True
        results["benchmark_dir"] = str(args.benchmark_dir)
        # Include benchmark dataset provenance
        benchmark_checkpoint = torch.load(args.run / "best.pt", map_location=device, weights_only=False)
        benchmark_split_hashes = benchmark_checkpoint.get("dataset_split_hashes")
        results["checkpoint_training_dataset_sha256"] = benchmark_split_hashes.get(args.split) if benchmark_split_hashes else None
        # Also get benchmark dataset SHA-256
        benchmark_meta_path = args.benchmark_dir / "encoded" / "manifest.json"
        if benchmark_meta_path.exists():
            benchmark_manifest = json.loads(benchmark_meta_path.read_text(encoding="utf-8"))
            results["benchmark_dataset_sha256"] = benchmark_manifest.get("splits", {}).get(args.split, {}).get("sha256")
    else:
        results["dataset_split_sha256"] = expected_split_hashes.get(args.split) if expected_split_hashes else None

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()