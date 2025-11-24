import torch
from torch import nn
from tqdm import tqdm

def train_energy(model, train_loader, device="cpu", epochs=10, lr=1e-3):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        total = 0

        for x, y in tqdm(train_loader, desc=f"[Energy] Epoch {epoch+1}/{epochs}"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            logits, energy = model(x)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            _, preds = logits.max(1)
            total += y.size(0)
            correct += preds.eq(y).sum().item()

        epoch_loss = running_loss / total
        acc = correct / total
        print(f"Epoch {epoch+1}: loss={epoch_loss:.4f}, acc={acc:.4f}")

    return model

import torch
import torch.nn.functional as F

def cosine_beta_schedule(T, s=0.008):
    steps = T + 1
    x = torch.linspace(0, T, steps)
    alphas_cumprod = torch.cos(((x / T) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return betas.clamp(0.0001, 0.02)

class DiffusionConfig:
    def __init__(self, T=1000, device="cpu"):
        self.T = T
        self.device = device
        self.betas = cosine_beta_schedule(T).to(device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat(
            [torch.tensor([1.0], device=device), self.alphas_cumprod[:-1]], dim=0
        )


def q_sample(x0, t, noise, alphas_cumprod):
    """
    Forward diffusion: x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) epsilon
    """
    sqrt_alpha_bar = alphas_cumprod[t].sqrt().view(-1, 1, 1, 1)
    sqrt_one_minus_alpha_bar = (1 - alphas_cumprod[t]).sqrt().view(-1, 1, 1, 1)
    return sqrt_alpha_bar * x0 + sqrt_one_minus_alpha_bar * noise


def train_diffusion(model, train_loader, device="cpu",
                    epochs=10, lr=2e-4, T=1000):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    cfg = DiffusionConfig(T=T, device=device)

    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        total = 0

        for x0, _ in tqdm(train_loader, desc=f"[Diffusion] Epoch {epoch+1}/{epochs}"):
            x0 = x0.to(device)
            batch_size = x0.size(0)
            t = torch.randint(0, T, (batch_size,), device=device).long()
            noise = torch.randn_like(x0)

            x_t = q_sample(x0, t, noise, cfg.alphas_cumprod)
            eps_hat = model(x_t, t)

            loss = F.mse_loss(eps_hat, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * batch_size
            total += batch_size

        epoch_loss = running_loss / total
        print(f"Epoch {epoch+1}: loss={epoch_loss:.4f}")

    return model, cfg

