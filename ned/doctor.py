"""Check PyTorch matrix multiplication and automatic differentiation."""

import argparse
import platform

import torch


def check_device(device: str) -> torch.Tensor:
    left = torch.ones((2, 3), device=device, requires_grad=True)
    right = torch.full((3, 2), 2.0, device=device, requires_grad=True)
    product = left @ right
    product.sum().backward()

    torch.testing.assert_close(product, torch.full_like(product, 6.0))
    torch.testing.assert_close(left.grad, torch.full_like(left, 4.0))
    torch.testing.assert_close(right.grad, torch.full_like(right, 2.0))
    return product.detach()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    available = torch.backends.mps.is_available()
    device = args.device
    if device == "auto":
        device = "mps" if available else "cpu"
    if device == "mps" and not available:
        parser.error("MPS is unavailable. Try --device cpu.")

    print("Python", platform.python_version())
    print("PyTorch", torch.__version__)
    print("MPS available", available)
    print("Selected device", device)
    print("Matrix product", check_device(device).tolist())
    print("Backward passed for both inputs")


if __name__ == "__main__":
    main()
