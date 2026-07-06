"""
Fully Connected Conditional VAE (FC-CVAE) for class-conditional
spectrogram augmentation.

Why fully connected instead of convolutional:
Spectrograms here are small (3, 9, 150). Strided conv layers crush this
to near-nothing (e.g. (64, 2, 19)) after a few downsampling steps, leaving
too little spatial information to reconstruct. Flattening and using FC
layers avoids that information loss regardless of spectrogram shape.
The class label is embedded and injected at both the encoder and decoder
so each activity occupies its own region of the latent space.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from config import WORKING_DIR


class FCCVAE(nn.Module):
    def __init__(self, in_channels=3, latent_dim=64,
                 freq_bins=9, time_bins=150, num_classes=18):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.freq_bins = freq_bins
        self.time_bins = time_bins
        self.embed_dim = 32
        self.flat_size = in_channels * freq_bins * time_bins

        self.label_emb = nn.Embedding(num_classes, self.embed_dim)

        self.encoder = nn.Sequential(
            nn.Linear(self.flat_size + self.embed_dim, 1024),
            nn.BatchNorm1d(1024), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256), nn.LeakyReLU(0.2),
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + self.embed_dim, 256),
            nn.BatchNorm1d(256), nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(1024, self.flat_size),
            nn.Sigmoid(),  # matches [0,1]-normalized spectrograms
        )

    def encode(self, x, lbl):
        y = self.label_emb(lbl)
        flat = x.reshape(x.size(0), -1)
        h = self.encoder(torch.cat([flat, y], dim=1))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        """z = mu + eps * std during training; returns mu directly at inference."""
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def decode(self, z, lbl, original_shape):
        y = self.label_emb(lbl)
        out = self.decoder(torch.cat([z, y], dim=1))
        return out.reshape(original_shape)

    def forward(self, x, lbl):
        mu, logvar = self.encode(x, lbl)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, lbl, x.shape)
        return recon, mu, logvar


def cvae_loss(recon, x, mu, logvar, beta=0.1):
    """Total = reconstruction (MSE) + beta * KL divergence."""
    recon_loss = F.mse_loss(recon, x, reduction="mean")
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    total = recon_loss + beta * kl_loss
    return total, recon_loss.item(), kl_loss.item()


def train_cvae(cvae, specs, labels, cfg, name, device):
    """Train FC-CVAE on one modality (accelerometer or gyroscope)."""
    epochs = cfg["vae_epochs"] if not cfg["smoke_test"] else cfg["smoke_vae_epochs"]
    bs = cfg["vae_batch_size"]
    lr = cfg["vae_lr"]
    beta = cfg["vae_beta"]

    loader = DataLoader(TensorDataset(specs, labels), batch_size=bs,
                         shuffle=True, num_workers=2, pin_memory=True)
    optim = torch.optim.Adam(cvae.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim, mode="min", patience=8, factor=0.5, min_lr=1e-6)

    print(f"\n{'-'*60}\nTraining FC-CVAE: {name} | beta={beta} lr={lr} epochs={epochs}")
    print(f"Input flat size: {cvae.flat_size:,} | Latent dim: {cvae.latent_dim}\n{'-'*60}")

    for epoch in range(1, epochs + 1):
        cvae.train()
        total, t_recon, t_kl = 0.0, 0.0, 0.0
        for x, lbl in loader:
            x, lbl = x.to(device), lbl.to(device)
            optim.zero_grad()
            recon, mu, logvar = cvae(x, lbl)
            loss, rl, kl = cvae_loss(recon, x, mu, logvar, beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cvae.parameters(), max_norm=1.0)
            optim.step()
            total += loss.item()
            t_recon += rl
            t_kl += kl

        n = len(loader)
        avg_loss = total / n
        scheduler.step(avg_loss)

        if epoch % max(1, epochs // 10) == 0 or epoch == epochs:
            print(f" Epoch [{epoch:>3d}/{epochs}] Total: {total/n:.5f} "
                  f"Recon: {t_recon/n:.5f} KL: {t_kl/n:.5f} "
                  f"LR: {optim.param_groups[0]['lr']:.2e}")

    save_path = WORKING_DIR + f"fcvae_{name.lower().replace(' ', '_')}.pth"
    torch.save(cvae.state_dict(), save_path)
    print(f" FC-CVAE saved -> {save_path}")
    return cvae


def augment_with_cvae(cvae, specs, labels, n_augment, device):
    """
    Generate synthetic spectrograms from a trained FC-CVAE.
    Always augments from real data only, never from previously
    synthesized samples, to avoid compounding drift.
    """
    cvae.eval()
    aug_specs, aug_labels = [], []
    with torch.no_grad():
        for i in tqdm(range(len(specs)), desc="Augmenting"):
            x = specs[i].unsqueeze(0).to(device).contiguous()
            lbl = labels[i].unsqueeze(0).to(device)
            mu, logvar = cvae.encode(x, lbl)
            for _ in range(n_augment):
                z = cvae.reparameterize(mu, logvar)
                gen = cvae.decode(z, lbl, x.shape).cpu().squeeze(0)
                aug_specs.append(gen)
                aug_labels.append(labels[i])

    aug_specs = torch.stack(aug_specs)
    aug_labels = torch.stack(aug_labels)
    all_specs = torch.cat([specs, aug_specs], dim=0)
    all_labels = torch.cat([labels, aug_labels], dim=0)
    return all_specs, all_labels
