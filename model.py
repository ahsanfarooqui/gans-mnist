"""Generator and Discriminator networks shared by training.py and testing.py."""

import torch
import torch.nn as nn

LATENT_DIM = 128
IMAGE_PIXELS = 28 * 28


class Generator(nn.Module):
    """Maps a latent noise vector (LATENT_DIM) to a 1x28x28 image in [-1, 1]."""

    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.in_feats = latent_dim
        self.out_feats = IMAGE_PIXELS
        self.fc0 = nn.Sequential(nn.Linear(self.in_feats, 256), nn.ReLU())
        self.fc1 = nn.Sequential(nn.Linear(256, 512), nn.ReLU())
        self.fc2 = nn.Sequential(nn.Linear(512, 1024), nn.ReLU())
        # Layer name kept as `fc4` so previously saved generator.pth files still load.
        self.fc4 = nn.Sequential(nn.Linear(1024, self.out_feats), nn.Tanh())

    def forward(self, x):
        x = self.fc0(x)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc4(x)
        return x.view(-1, 1, 28, 28)


class Discriminator(nn.Module):
    """Outputs the probability that a 1x28x28 image is real."""

    def __init__(self):
        super().__init__()
        self.in_feats = IMAGE_PIXELS
        self.out_feats = 1
        self.fc0 = nn.Sequential(nn.Linear(self.in_feats, 512), nn.ReLU())
        self.fc1 = nn.Sequential(nn.Linear(512, 256), nn.ReLU())
        self.fc2 = nn.Sequential(nn.Linear(256, 128), nn.ReLU())
        self.fc3 = nn.Sequential(nn.Linear(128, 64), nn.ReLU())
        self.fc4 = nn.Sequential(nn.Linear(64, self.out_feats), nn.Sigmoid())

    def forward(self, x):
        x = x.view(-1, IMAGE_PIXELS)
        x = self.fc0(x)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        return self.fc4(x)


def noise(n, device, latent_dim=LATENT_DIM):
    """Sample `n` latent vectors from a standard normal distribution."""
    return torch.randn(n, latent_dim, device=device)
