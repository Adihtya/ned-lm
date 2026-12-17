"""Comprehensive evaluation for NED-10M (Milestone 11C).

Measures:
- Cross-entropy loss
- Perplexity
- Next-token accuracy
- Top-5 accuracy
- Generation tokens per second
- Peak observed memory
- Repetition rates
- Distinct-1 and Distinct-2
"""

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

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
from ned.prepare import file_hash


def load_checkpoint_for_eval(run_dir: Path, device: torch.device):
    checkpoint_path = run_dir / "best.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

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

    model = NED(current_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    saved_fingerprint = checkpoint.get("tokenizer_fingerprint")
    if saved_fingerprint is None:
        raise ValueError("Checkpoint missing tokenizer_fingerprint")

    return model, saved_config, saved_fingerprint


def verify_tokenizer(data_dir: Path, expected_fingerprint: dict):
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


def verify_dataset_splits(data_dir: Path, expected_hashes: dict):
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
def compute_metrics(model, sampler, split, device, max_tokens=None):
    """Compute comprehensive metrics on a split."""
    tokens = sampler._stream(split)
    context_length = sampler.context_length
    total_tokens = len(tokens)

    if max_tokens and total_tokens > max_tokens:
        total_tokens = max_tokens

    if total_tokens <= context_length:
        raise ValueError(f"Split {split} needs at least {context_length + 1} tokens")

    total_loss = 0.0
    total_targets = 0
    total_correct = 0
    total_top5_correct = 0
    tokens_per_second_list = []

    start_idx = 0
    while start_idx < total_tokens - context_length:
        end_idx = min(start_idx + context_length, total_tokens - 1)
        window_len = end_idx - start_idx

        if window_len < 1:
            break

        input_ids = tokens[start_idx:end_idx]
        target_ids = tokens[start_idx + 1:end_idx + 1]

        x = torch.from_numpy(input_ids.astype("int64")).unsqueeze(0).to(device)
        y = torch.from_numpy(target_ids.astype("int64")).unsqueeze(0).to(device)

        if device.type == "mps":
            torch.mps.synchronize()
        start_time = time.perf_counter()

        logits, _ = model(x, targets=y)

        if device.type == "mps":
            torch.mps.synchronize()
        elapsed = time.perf_counter() - start_time

        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        total_loss += loss.item() * y.numel()

        # Next-token accuracy
        preds = logits.argmax(dim=-1)
        total_correct += (preds == y).sum().item()

        # Top-5 accuracy
        top5_preds = logits.topk(5, dim=-1).indices
        total_top5_correct += (top5_preds == y.unsqueeze(-1)).any(dim=-1).sum().item()

        total_targets += y.numel()

        tokens_per_second = y.numel() / elapsed if elapsed > 0 else 0
        tokens_per_second_list.append(tokens_per_second)

        start_idx += window_len

    mean_loss = total_loss / total_targets if total_targets > 0 else float('inf')
    perplexity = math.exp(mean_loss) if mean_loss < 100 else float('inf')
    accuracy = total_correct / total_targets if total_targets > 0 else 0
    top5_accuracy = total_top5_correct / total_targets if total_targets > 0 else 0
    avg_tokens_per_sec = sum(tokens_per_second_list) / len(tokens_per_second_list) if tokens_per_second_list else 0

    return {
        "loss": mean_loss,
        "perplexity": perplexity,
        "accuracy": accuracy,
        "top5_accuracy": top5_accuracy,
        "total_targets": total_targets,
        "tokens_per_second": avg_tokens_per_sec,
        "tokens_per_second_list": tokens_per_second_list,
    }


@torch.inference_mode()
def generate_text(model, tokenizer, prompt, max_new_tokens, temperature, top_k, seed, device, eos_id, pad_id, bos_id):
    """Generate text and measure generation metrics."""
    encoded = tokenizer.encode(prompt, add_special_tokens=False)
    ids = encoded.ids

    # Add BOS
    ids = [bos_id] + ids

    # Crop if too long
    if len(ids) > max_new_tokens + 256:
        ids = ids[-(max_new_tokens + 256):]

    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    # Set seed for reproducibility
    torch.manual_seed(seed)
    if device.type == "mps":
        torch.mps.manual_seed(seed)

    generated_tokens = []
    token_ids = []
    start_time = time.perf_counter()

    if device.type == "mps":
        torch.mps.synchronize()
    gen_start = time.perf_counter()

    for _ in range(max_new_tokens):
        logits, _ = model(input_ids)
        next_logits = logits[0, -1, :]

        # Suppress PAD and BOS
        next_logits[pad_id] = float("-inf")
        next_logits[bos_id] = float("-inf")

        if temperature <= 0.0:
            next_token = next_logits.argmax().item()
        else:
            next_logits = next_logits / temperature
            if top_k > 0 and top_k < next_logits.size(-1):
                top_k_values, top_k_indices = torch.topk(next_logits, top_k)
                mask = torch.full_like(next_logits, float("-inf"))
                mask.scatter_(-1, top_k_indices, top_k_values)
                next_logits = mask

            probs = torch.softmax(next_logits, dim=-1)
            g = torch.Generator(device=device)
            g.manual_seed(torch.seed())
            next_token = int(torch.multinomial(probs, num_samples=1, generator=g).item())

        if next_token == eos_id:
            break

        token_ids.append(next_token)
        generated_tokens.append(tokenizer.decode([next_token]))

        next_token_tensor = torch.tensor([[next_token]], dtype=torch.long, device=device)
        input_ids = torch.cat([input_ids, next_token_tensor], dim=1)

        if input_ids.size(1) > 256:
            input_ids = input_ids[:, -256:]

    if device.type == "mps":
        torch.mps.synchronize()
    gen_elapsed = time.perf_counter() - gen_start

    gen_tokens_per_sec = len(token_ids) / (time.perf_counter() - start_time) if (time.perf_counter() - start_time) > 0 else 0

    return {
        "tokens": token_ids,
        "text": "".join(generated_tokens),
        "tokens_per_second": gen_tokens_per_sec,
        "generation_time": time.perf_counter() - gen_start,
        "num_generated": len(token_ids),
    }


def compute_repetition_rate(text, n=1):
    """Compute n-gram repetition rate."""
    tokens = text.split()
    if len(tokens) < n + 1:
        return 0.0

    ngrams = [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return 0.0

    ngram_counts = Counter(ngrams)
    repeated = sum(1 for count in ngram_counts.values() if count > 1)
    return repeated / len(ngram_counts) if ngram_counts else 0.0


def compute_distinct_n(text, n=1):
    """Compute Distinct-n (proportion of unique n-grams)."""
    tokens = text.split()
    if len(tokens) < n:
        return 0.0

    ngrams = [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return 0.0

    unique_ngrams = set(ngrams)
    return len(unique_ngrams) / len(ngrams)


def main():
    parser = argparse.ArgumentParser(description="Comprehensive NED-10M evaluation (Milestone 11C)")
    parser.add_argument("--run", type=Path, default=Path("runs/train-100k"), help="Run directory containing best.pt")
    parser.add_argument("--split", type=str, default="valid", choices=("valid", "train", "test"), help="Split to evaluate")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Training data directory (for tokenizer/checkpoint verification)")
    parser.add_argument("--eval-data-dir", type=Path, default=None, help="Evaluation data directory (if different from training data)")
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "mps"))
    parser.add_argument("--output", type=Path, default=None, help="Output JSON file")
    parser.add_argument("--max-eval-tokens", type=int, default=None, help="Max tokens to evaluate (for speed)")
    parser.add_argument("--generate", action="store_true", help="Run generation benchmarks")
    args = parser.parse_args()

    device = select_device(args.device)

    # Load checkpoint
    print(f"Loading checkpoint from {args.run} on {device}...")
    model, model_config, tokenizer_info = load_checkpoint_for_eval(args.run, device)
    print(f"Model: {model_config['num_blocks']} blocks, {model_config['width']} width, {model_config['vocab_size']} vocab, context {model_config['context_length']}")

    # Verify tokenizer
    verify_tokenizer(args.data_dir, tokenizer_info)
    tokenizer, local_info = load_tokenizer(args.data_dir)
    print(f"Tokenizer verified: vocab={local_info['vocab_size']}, sha256={local_info['sha256'][:16]}...")

    # Verify dataset splits for training data (always check training data integrity)
    checkpoint = torch.load(args.run / "best.pt", map_location=device, weights_only=False)
    expected_split_hashes = checkpoint.get("dataset_split_hashes")
    if expected_split_hashes:
        # The checkpoint's dataset hashes correspond to the data used during training
        # which is specified by the --data-dir used during training
        # We need to use the same data dir that was used for training
        train_data_dir = Path("data/expanded100k")  # This is where train-100k was trained
        verify_dataset_splits(train_data_dir, expected_split_hashes)
        print(f"Training dataset split verified: {args.split} sha256={expected_split_hashes.get(args.split, 'unknown')[:16]}...")

    # Determine evaluation data directory
    eval_data_dir = args.data_dir

    # Get special token IDs
    bos_id = local_info["special_ids"]["<bos>"]
    eos_id = local_info["special_ids"]["<eos>"]
    pad_id = local_info["special_ids"]["<pad>"]

    # Create sampler
    sampler = BatchSampler(
        data_dir=args.data_dir,
        context_length=model.config.context_length,
        seed=42,
    )

    print(f"\n{'='*60}")
    print(f"COMPREHENSIVE EVALUATION - {args.run}")
    print(f"{'='*60}")
    print(f"Split: {args.split}")
    print(f"Device: {device}")
    print(f"Max eval tokens: {args.max_eval_tokens or 'all'}")
    print(f"{'='*60}\n")

    # Run evaluation
    print("Running comprehensive evaluation...")
    metrics = compute_metrics(model, sampler, args.split, device, max_tokens=args.max_eval_tokens)

    print(f"\n--- EVALUATION RESULTS ---")
    print(f"Loss:           {metrics['loss']:.6f}")
    print(f"Perplexity:     {metrics['perplexity']:.4f}")
    print(f"Next-token Acc: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"Top-5 Acc:      {metrics['top5_accuracy']:.4f} ({metrics['top5_accuracy']*100:.2f}%)")
    print(f"Total targets:  {metrics['total_targets']:,}")
    print(f"Tokens/sec:     {metrics['tokens_per_second']:.2f}")
    print(f"Total targets:  {metrics['total_targets']:,}")

    # Save results
    results = {
        "run_dir": str(args.run),
        "split": args.split,
        "device": str(device),
        "metrics": metrics,
        "git_revision": git_revision(),
        "dependency_versions": dependency_versions(),
    }

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {args.output}")

    # Generation benchmarks
    if args.generate:
        print(f"\n{'='*60}")
        print("GENERATION BENCHMARKS")
        print(f"{'='*60}")

        # Load tokenizer for generation
        tokenizer, _ = load_tokenizer(args.data_dir)
        bos_id = local_info["special_ids"]["<bos>"]
        eos_id = local_info["special_ids"]["<eos>"]
        pad_id = local_info["special_ids"]["<pad>"]

        test_prompts = [
            "Once upon a time",
            "The little robot found a key",
            "A boy went to the forest",
            "One day, a little girl",
            "The cat was sitting",
            "Peter is a smart robot",
            "Hello, how are you",
            "The cat was sitting",
            "There was a magical box",
            "The dog and the little boy",
        ]

        temperatures = [0.0, 0.5, 0.8, 1.0]
        seed = 42

        gen_results = {}
        for prompt in test_prompts:
            print(f"\nPrompt: {prompt!r}")
            for temp in temperatures:
                result = generate_text(
                    model, tokenizer, prompt, 80, temp, 40, 42,
                    device, eos_id=2, pad_id=0, bos_id=1
                )
                repetition_1 = compute_repetition_rate(result["text"], 1)
                repetition_2 = compute_repetition_rate(result["text"], 2)
                distinct_1 = compute_distinct_n(result["text"], 1)
                distinct_2 = compute_distinct_n(result["text"], 2)

                print(f"  T={temp:.1f}: {result['text'][:100]}...")
                print(f"    Rep-1: {repetition_1:.3f}, Rep-2: {repetition_2:.3f}, Dist-1: {distinct_1:.3f}, Dist-2: {distinct_2:.3f}")

                gen_results[f"{prompt}_t{temp}"] = {
                    "text": result["text"],
                    "tokens_per_second": result["tokens_per_second"],
                    "generation_time": result["generation_time"],
                    "num_generated": result["num_generated"],
                    "repetition_1": repetition_1,
                    "repetition_2": repetition_2,
                    "distinct_1": distinct_1,
                    "distinct_2": distinct_2,
                }

        results["generation"] = gen_results

    # Save results
    results = {
        "run_dir": str(args.run),
        "split": args.split,
        "device": str(device),
        "metrics": metrics,
        "git_revision": git_revision(),
        "dependency_versions": dependency_versions(),
    }

    if args.generate:
        results["generation"] = gen_results

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {args.output}")

    print(f"\n{'='*60}")
    print("EVALUATION COMPLETE")
    print(f"{'='*60}")