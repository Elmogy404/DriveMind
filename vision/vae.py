"""Convolutional VAE for 84x84 front-camera frames."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class VAEEncoder(nn.Module):
    def __init__(self, latent_dim: int = 32, in_channels: int = 3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(256 * 5 * 5, latent_dim)
        self.fc_logvar = nn.Linear(256 * 5 * 5, latent_dim)
        self.latent_dim = latent_dim

    def forward(self, x: torch.Tensor):
        h = self.conv(x)
        h = h.reshape(h.shape[0], -1)
        return self.fc_mu(h), self.fc_logvar(h)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)[0]


class VAEDecoder(nn.Module):
    def __init__(self, latent_dim: int = 32, out_channels: int = 3):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 256 * 5 * 5)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).reshape(z.shape[0], 256, 5, 5)
        x = self.deconv(h)
        # 4 stride-2 convolutions map 5 -> 80; resize to the 84x84 target.
        return F.interpolate(x, size=(84, 84), mode="bilinear", align_corners=False)


class VAE(nn.Module):
    def __init__(self, latent_dim: int = 32, in_channels: int = 3):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.encoder = VAEEncoder(latent_dim=self.latent_dim, in_channels=in_channels)
        self.decoder = VAEDecoder(latent_dim=self.latent_dim, out_channels=in_channels)

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encoder(x)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        recon = self.decoder(z)
        return recon, mu, logvar

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder.encode(x)


def vae_loss(recon, target, mu, logvar, beta: float = 0.001):
    # Images are in [0, 1]; use sum reconstruction + KL as in standard VAE.
    recon_loss = F.mse_loss(recon, target, reduction="none").flatten(1).sum(dim=1).mean()
    kl = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
    return recon_loss + float(beta) * kl, recon_loss, kl


def save_vae(path: Path, model: VAE, *, metadata: Optional[Mapping[str, Any]] = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "latent_dim": int(model.latent_dim),
        "in_channels": 3,
        "image_shape": [84, 84, 3],
        "metadata": dict(metadata or {}),
    }
    torch.save(payload, path)
    return path


def load_vae(path: Path, *, device: Any = "cpu") -> tuple[VAE, dict[str, Any]]:
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    model = VAE(latent_dim=int(payload["latent_dim"]), in_channels=int(payload.get("in_channels", 3)))
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    return model, payload
