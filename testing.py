"""Generate MNIST-like digits from a trained generator.

Examples:
    python testing.py                         # show a 4x4 grid from generator.pth
    python testing.py -n 64 --save digits.png # save an 8x8 grid instead of showing it
"""

import argparse
import math

import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid

from model import Generator, noise


def main():
    p = argparse.ArgumentParser(description="Sample digits from a trained GAN generator")
    p.add_argument("--weights", default="generator.pth")
    p.add_argument("-n", "--num", type=int, default=16, help="number of digits to generate")
    p.add_argument("--save", default=None, help="save the grid to this image file instead of showing it")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = torch.device("cpu")
    generator = Generator()
    generator.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    generator.eval()

    with torch.no_grad():
        imgs = generator(noise(args.num, device))
    grid = make_grid(imgs, nrow=max(1, int(math.sqrt(args.num))), normalize=True, value_range=(-1, 1))

    plt.figure(figsize=(6, 6))
    plt.imshow(grid.permute(1, 2, 0).numpy(), cmap="gray")
    plt.axis("off")
    plt.title(f"{args.num} generated digits")
    if args.save:
        plt.savefig(args.save, bbox_inches="tight")
        print(f"Saved to {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
