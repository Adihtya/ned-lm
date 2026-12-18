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
import resource
import time
from collections import Counter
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

    if max_tokens is not None:
        total_tokens = min(total_tokens, max_tokens + 1)
    if total_tokens < 2:
        raise ValueError("Need at least one next-token target")

    started = time.perf_counter()
    total_loss = 0.0
    total_targets = 0
    total_correct = 0
    total_top5_correct = 0

    # The last token is a target only. Include the final partial window.
    start_idx = 0
    while start_idx < total_tokens - 1:
        end_idx = min(start_idx + context_length, total_tokens - 1)
        window_len = end_idx - start_idx

        input_ids = tokens[start_idx:end_idx]
        target_ids = tokens[start_idx + 1:end_idx + 1]

        x = torch.from_numpy(input_ids.astype("int64")).unsqueeze(0).to(device)
        y = torch.from_numpy(target_ids.astype("int64")).unsqueeze(0).to(device)

        logits, loss = model(x, targets=y)
        total_loss += loss.item() * y.numel()

        # Next-token accuracy
        preds = logits.argmax(dim=-1)
        total_correct += (preds == y).sum().item()

        # Top-5 accuracy
        top5_preds = logits.topk(5, dim=-1).indices
        total_top5_correct += (top5_preds == y.unsqueeze(-1)).any(dim=-1).sum().item()

        total_targets += y.numel()

        start_idx += window_len

    mean_loss = total_loss / total_targets if total_targets > 0 else float('inf')
    perplexity = math.exp(mean_loss) if mean_loss < 100 else float('inf')
    accuracy = total_correct / total_targets if total_targets > 0 else 0
    top5_accuracy = total_top5_correct / total_targets if total_targets > 0 else 0
    avg_tokens_per_sec = total_targets / (time.perf_counter() - started)

    return {
        "loss": mean_loss,
        "perplexity": perplexity,
        "accuracy": accuracy,
        "top5_accuracy": top5_accuracy,
        "total_targets": total_targets,
        "tokens_per_second": avg_tokens_per_sec,
    }


@torch.inference_mode()
def generate_text(model, tokenizer, prompt, max_new_tokens, temperature, top_k, seed, device, eos_id, pad_id, bos_id):
    """Generate text and measure generation metrics."""
    encoded = tokenizer.encode(prompt, add_special_tokens=False)
    ids = encoded.ids

    # Add BOS
    ids = [bos_id] + ids

    context = model.config.context_length
    input_ids = torch.tensor([ids[-context:]], dtype=torch.long, device=device)
    generator = torch.Generator().manual_seed(seed)
    token_ids = []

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
            next_token = torch.multinomial(probs.cpu(), 1, generator=generator).item()

        if next_token == eos_id:
            break

        token_ids.append(next_token)


        next_token_tensor = torch.tensor([[next_token]], dtype=torch.long, device=device)
        input_ids = torch.cat([input_ids, next_token_tensor], dim=1)

        if input_ids.size(1) > context:
            input_ids = input_ids[:, -context:]

    if device.type == "mps":
        torch.mps.synchronize()
    gen_elapsed = time.perf_counter() - gen_start

    gen_tokens_per_sec = len(token_ids) / gen_elapsed

    return {
        "tokens": token_ids,
        "text": tokenizer.decode(token_ids),
        "tokens_per_second": gen_tokens_per_sec,
        "generation_time": gen_elapsed,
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--eval-data-dir", type=Path)
    parser.add_argument("--split", choices=["valid"], default="valid")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-eval-tokens", type=int)
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    device = select_device(args.device)
    model, config, fingerprint = load_checkpoint_for_eval(args.run, device)
    checkpoint = torch.load(args.run / "best.pt", map_location="cpu", weights_only=False)
    hashes = checkpoint["dataset_split_hashes"]
    verify_dataset_splits(args.data_dir, hashes)
    benchmark = args.eval_data_dir or args.data_dir
    for root in {args.data_dir, benchmark}:
        verify_tokenizer(root, fingerprint)
    tokenizer, info = load_tokenizer(args.data_dir)
    sampler = BatchSampler(data_dir=benchmark, context_length=config["context_length"], seed=42)
    result = dict(run=str(args.run), device=str(device), tokenizer=fingerprint,
                  checkpoint_sha256=file_hash(args.run / "best.pt"),
                  training_dir=str(args.data_dir), training_hash=hashes["train"],
                  benchmark=str(benchmark), valid_hash=dataset_split_hashes(benchmark)["valid"],
                  versions=dependency_versions(), revision=git_revision())
    result["metrics"] = compute_metrics(model, sampler, "valid", device, args.max_eval_tokens)
    print(result["metrics"], flush=True)
    if args.generate:
        result["samples"] = benchmark_samples(model, tokenizer, info, device)
    result["peak_rss_native"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)


PROMPTS = {
    "story": ["Once upon a time", "A tiny boat sailed", "The forest was quiet until",
              "Under the stairs lived", "At midnight the clock"],
    "grammar": ["The two cats were", "Yesterday I went", "She has never",
                "If it rains tomorrow,", "They are playing"],
    "character": ["Peter is a smart robot.", "Mina is a shy mouse. Mina",
                  "Tom cannot swim. At the pool he", "Leo loves music. Leo",
                  "My name is Jack. I"],
    "object": ["The little robot found a key.", "The ball is red. Its color is",
               "In the box is a pear. I opened the box and saw",
               "I hid a coin in my shoe. The coin was", "The blue kite flew. The kite was"],
    "cause": ["The glass fell and", "Because the ice melted,", "He forgot his umbrella so",
              "The candle went out because", "The plant had no water so"],
    "dialogue": ['"Hello," said Anna.', '"Where are you?" asked Dad.',
                 '"Can I help?"', '"Thank you," she said.', '"What happened?"'],
    "context": ["Sam has a dog named Pip. After lunch Sam called",
                "I live in Goa. After my trip I returned home to",
                "My bag is green. I lost it. I searched for my",
                "We met on Friday. The day we met was",
                "Ben gave Sue a toy. Now the toy belongs to"],
    "reasoning": ["One plus two equals", "I had three apples and ate one. I have",
                  "A is bigger than B. B is bigger than C. The biggest is",
                  "Today is Monday. Tomorrow is", "Two pairs of socks make"],
    "knowledge": ["The capital of India is", "Earth orbits the", "Water freezes at",
                  "A baby cat is called a", "The largest ocean is"],
    "instructions": ["Say only yes.", "List two fruits.", "Mujhe ek kahani sunao.",
                     "Peter, time batao.", "Hindi mein hello bolo."],
}


def benchmark_samples(model, tokenizer, info, device):
    special = info["special_ids"]
    rows = []
    for category, prompts in PROMPTS.items():
        for prompt in prompts:
            for temp in (0.0, 0.5, 0.8, 1.0):
                sample = generate_text(model, tokenizer, prompt, 32, temp, 40, 42, device,
                                       special["<eos>"], special["<pad>"], special["<bos>"])
                sample.update(category=category, prompt=prompt, temperature=temp,
                              seed=42, top_k=40, limit=32)
                for n in (1, 2):
                    sample[f"rep{n}"] = compute_repetition_rate(sample["text"], n)
                    sample[f"dist{n}"] = compute_distinct_n(sample["text"], n)
                rows.append(sample)
    return rows


if __name__ == "__main__":
    main()
