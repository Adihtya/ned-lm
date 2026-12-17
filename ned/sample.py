"""Text generation for NED (page 15).

Implements greedy decoding, temperature sampling, and top-k sampling for
the trained NED decoder. Loads the trusted local best.pt checkpoint,
verifies architecture and tokenizer compatibility, and runs generation
in inference mode with explicit random seed control.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

from ned.config import NEDConfig
from ned.model import NED
from ned.tokenize import load_tokenizer
from ned.train import (
    select_device,
    tokenizer_fingerprint,
    dependency_versions,
    git_revision,
)


def load_checkpoint(run_dir: Path, device: torch.device) -> tuple[NED, dict, dict]:
    """Load the best.pt checkpoint and verify compatibility.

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


def encode_prompt(
    tokenizer,
    prompt: str,
    max_context: int,
    bos_id: int,
    eos_id: int,
) -> torch.Tensor:
    """Encode a generation prompt following training convention.

    Training convention: each story is wrapped as <bos> story <eos>.
    For generation, we follow the BOS convention but do NOT append a
    terminal EOS to the prompt — the model should generate from the
    prompt naturally.

    Args:
        tokenizer: Hugging Face tokenizer
        prompt: Input text prompt
        max_context: Maximum context length (256 for NED-10M)
        bos_id: BOS token ID (1)
        eos_id: EOS token ID (2)

    Returns:
        Tensor of shape (1, T) with token IDs, T <= max_context
    """
    # Encode the prompt WITHOUT the post-processor (which adds BOS/EOS)
    # We want raw token IDs for the prompt text only.
    encoded = tokenizer.encode(prompt, add_special_tokens=False)
    ids = encoded.ids

    # Check for literal special-token strings in the prompt
    # The tokenizer.encode_special_tokens=True means "<bos>" etc. are
    # encoded as their special IDs if they appear literally.
    # This is the intended behavior — treat them as text.

    # Crop from the left if too long (keep most recent tokens)
    # Reserve 1 position for BOS
    if len(ids) >= max_context:
        ids = ids[-(max_context - 1):]

    # Prepend BOS (matching training convention)
    ids = [bos_id] + ids

    return torch.tensor([ids], dtype=torch.long)


@torch.inference_mode()
def generate_greedy(
    model: NED,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_id: int,
    pad_id: int,
    bos_id: int,
) -> list[int]:
    """Greedy decoding: always pick the highest-probability next token.

    Args:
        model: NED model in eval mode
        input_ids: Tensor of shape (1, T) with initial tokens
        max_new_tokens: Maximum tokens to generate
        eos_id: EOS token ID (stops generation when produced)
        pad_id: PAD token ID (should never be generated)

    Returns:
        List of generated token IDs (excluding the input prompt)
    """
    generated = []
    current_ids = input_ids.clone()

    for _ in range(max_new_tokens):
        # Forward pass
        logits, _ = model(current_ids)
        # logits shape: (1, T, vocab_size)
        next_logits = logits[0, -1, :]  # Last position, shape (vocab_size,)

        # Suppress PAD and BOS tokens (never generate them)
        # PAD (0) is padding, BOS (1) only appears at sequence start
        next_logits[pad_id] = float("-inf")
        next_logits[bos_id] = float("-inf")

        # Greedy: argmax
        next_token = int(next_logits.argmax().item())

        # Stop at EOS
        if next_token == eos_id:
            break

        generated.append(next_token)

        # Append to sequence and continue
        # Rebuild positions: model handles this internally via position_embedding
        next_token_tensor = torch.tensor([[next_token]], dtype=torch.long, device=current_ids.device)
        current_ids = torch.cat([current_ids, next_token_tensor], dim=1)

        # Crop if exceeding context length (shouldn't happen with max_new_tokens limit)
        if current_ids.size(1) > model.config.context_length:
            current_ids = current_ids[:, -model.config.context_length :]

    return generated


@torch.inference_mode()
def generate_temperature(
    model: NED,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    eos_id: int,
    pad_id: int,
    bos_id: int,
    seed: int,
) -> list[int]:
    """Temperature sampling with top-k filtering.

    Args:
        model: NED model in eval mode
        input_ids: Tensor of shape (1, T) with initial tokens
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature (> 0). 0.0 -> greedy (handled separately)
        top_k: Top-k filtering (1 = greedy, > vocab_size = no filtering)
        eos_id: EOS token ID (stops generation when produced)
        pad_id: PAD token ID (should never be generated)
        seed: Random seed for reproducibility

    Returns:
        List of generated token IDs (excluding the input prompt)
    """
    if temperature <= 0.0:
        return generate_greedy(model, input_ids, max_new_tokens, eos_id, pad_id, bos_id)

    # Create local RNG for reproducible sampling
    rng = torch.Generator(device=input_ids.device)
    rng.manual_seed(seed)

    generated = []
    current_ids = input_ids.clone()

    for _ in range(max_new_tokens):
        logits, _ = model(current_ids)
        next_logits = logits[0, -1, :]  # (vocab_size,)

        # Suppress PAD and BOS tokens (never generate them)
        # PAD (0) is padding, BOS (1) only appears at sequence start
        next_logits[pad_id] = float("-inf")
        next_logits[bos_id] = float("-inf")

        # Apply temperature
        next_logits = next_logits / temperature

        # Top-k filtering
        if top_k > 0 and top_k < next_logits.size(-1):
            # Get top-k values and indices
            top_k_values, top_k_indices = torch.topk(next_logits, top_k)
            # Create mask for non-top-k positions
            mask = torch.full_like(next_logits, float("-inf"))
            mask.scatter_(-1, top_k_indices, top_k_values)
            next_logits = mask

        # Sample from the filtered distribution
        probs = torch.softmax(next_logits, dim=-1)
        next_token = int(torch.multinomial(probs, num_samples=1, generator=rng).item())

        # Stop at EOS
        if next_token == eos_id:
            break

        generated.append(next_token)

        # Append to sequence
        next_token_tensor = torch.tensor([[next_token]], dtype=torch.long, device=current_ids.device)
        current_ids = torch.cat([current_ids, next_token_tensor], dim=1)

        # Crop if exceeding context length
        if current_ids.size(1) > model.config.context_length:
            current_ids = current_ids[:, -model.config.context_length :]

    return generated


def decode_tokens(tokenizer, token_ids: list[int]) -> str:
    """Decode token IDs to text, stopping at first EOS if present."""
    # Find first EOS (token 2) and truncate there
    try:
        eos_pos = token_ids.index(2)
        token_ids = token_ids[:eos_pos]
    except ValueError:
        pass  # No EOS found, decode all

    return tokenizer.decode(token_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="NED text generation (page 15)")
    parser.add_argument(
        "--run",
        type=Path,
        default=Path("runs/pilot02"),
        help="Run directory containing best.pt checkpoint",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Once upon a time",
        help="Text prompt for generation",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=80,
        help="Maximum new tokens to generate",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature (0.0 = greedy)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=40,
        help="Top-k filtering (1 = greedy, 0 = no filtering)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling",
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
        help="Data directory for tokenizer verification",
    )
    args = parser.parse_args()

    # Select device
    device = select_device(args.device)

    # Load checkpoint and verify
    print(f"Loading checkpoint from {args.run} on {device}...")
    model, model_config, tokenizer_info = load_checkpoint(args.run, device)
    print(f"Model: {model_config['num_blocks']} blocks, {model_config['width']} width, "
          f"{model_config['vocab_size']} vocab, context {model_config['context_length']}")

    # Verify tokenizer
    verify_tokenizer(args.data_dir, tokenizer_info)
    tokenizer, local_info = load_tokenizer(args.data_dir)
    print(f"Tokenizer verified: vocab={local_info['vocab_size']}, "
          f"sha256={local_info['sha256'][:16]}...")

    # Get special token IDs
    bos_id = local_info["special_ids"]["<bos>"]  # 1
    eos_id = local_info["special_ids"]["<eos>"]  # 2
    pad_id = local_info["special_ids"]["<pad>"]  # 0

    # Encode prompt
    input_ids = encode_prompt(
        tokenizer,
        args.prompt,
        max_context=model.config.context_length,
        bos_id=bos_id,
        eos_id=eos_id,
    ).to(device)

    print(f"Prompt: {args.prompt!r}")
    print(f"Encoded prompt length: {input_ids.size(1)} tokens")
    print(f"Max new tokens: {args.max_new_tokens}")
    print(f"Temperature: {args.temperature}, Top-k: {args.top_k}, Seed: {args.seed}")

    # Generate
    if args.temperature <= 0.0:
        generated_ids = generate_greedy(
            model, input_ids, args.max_new_tokens, eos_id, pad_id, bos_id
        )
        mode = "greedy"
    else:
        generated_ids = generate_temperature(
            model,
            input_ids,
            args.max_new_tokens,
            args.temperature,
            args.top_k,
            eos_id,
            pad_id,
            bos_id,
            args.seed,
        )
        mode = f"temp={args.temperature}, top_k={args.top_k}"

    # Decode and print
    generated_text = decode_tokens(tokenizer, generated_ids)
    full_text = args.prompt + generated_text

    print(f"\n--- Generation ({mode}) ---")
    print(full_text)
    print(f"\nGenerated {len(generated_ids)} tokens.")


if __name__ == "__main__":
    main()