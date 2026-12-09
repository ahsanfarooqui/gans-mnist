"""Train a fully connected GAN on MNIST.

Examples:
    python training.py                       # 100 epochs, data in ./data
    python training.py --epochs 20 --batch-size 128
    python training.py --data-dir /content/drive/MyDrive   # e.g. on Google Colab
"""

import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import MNIST
from torchvision.utils import make_grid, save_image

from model import Discriminator, Generator, noise


def parse_args():
    p = argparse.ArgumentParser(description="Train a GAN on MNIST")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--k", type=int, default=1,
                   help="discriminator updates per generator update")
    p.add_argument("--data-dir", default="./data", help="where MNIST is downloaded/stored")
    p.add_argument("--out", default="generator.pth", help="path for the trained generator weights")
    p.add_argument("--samples-dir", default="samples",
                   help="folder for a sample image grid after each epoch ('' to disable)")
    p.add_argument("--seed", type=int, default=None, help="random seed for reproducibility")
    return p.parse_args()


def main():
    args = parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    trainset = MNIST(root=args.data_dir, train=True, download=True, transform=transform)
    trainloader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True)

    generator = Generator().to(device)
    discriminator = Discriminator().to(device)
    gen_optim = optim.Adam(generator.parameters(), lr=args.lr)
    dis_optim = optim.Adam(discriminator.parameters(), lr=args.lr)
    criteria = nn.BCELoss()

    def discriminator_step(real_data, fake_data):
        """Push D(real) towards 1 and D(fake) towards 0."""
        size = real_data.size(0)
        dis_optim.zero_grad()
        real_error = criteria(discriminator(real_data), torch.ones(size, 1, device=device))
        fake_error = criteria(discriminator(fake_data), torch.zeros(size, 1, device=device))
        (real_error + fake_error).backward()
        dis_optim.step()
        return (real_error + fake_error).item()

    def generator_step(fake_data):
        """Maximise D(G(z)) by labelling fakes as real."""
        size = fake_data.size(0)
        gen_optim.zero_grad()
        error = criteria(discriminator(fake_data), torch.ones(size, 1, device=device))
        error.backward()
        gen_optim.step()
        return error.item()

    fixed_noise = noise(64, device)
    if args.samples_dir:
        os.makedirs(args.samples_dir, exist_ok=True)

    g_losses, d_losses = [], []
    num_batches = len(trainloader)
    for epoch in range(args.epochs):
        generator.train()
        discriminator.train()
        g_error = d_error = 0.0
        for imgs, _ in trainloader:
            n = imgs.size(0)
            real_data = imgs.to(device)
            for _ in range(args.k):
                fake_data = generator(noise(n, device)).detach()
                d_error += discriminator_step(real_data, fake_data)
            g_error += generator_step(generator(noise(n, device)))

        g_losses.append(g_error / num_batches)
        d_losses.append(d_error / (num_batches * args.k))
        print(f"Epoch {epoch + 1}/{args.epochs}  "
              f"generator loss: {g_losses[-1]:.6f}  discriminator loss: {d_losses[-1]:.6f}")

        if args.samples_dir:
            generator.eval()
            with torch.no_grad():
                grid = make_grid(generator(fixed_noise).cpu(), normalize=True, value_range=(-1, 1))
            save_image(grid, os.path.join(args.samples_dir, f"epoch_{epoch + 1:03d}.png"))

    torch.save(generator.state_dict(), args.out)
    print(f"Training is done! Generator weights saved to {args.out}")


if __name__ == "__main__":
    main()
