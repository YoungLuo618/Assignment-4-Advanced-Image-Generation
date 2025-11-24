import torch
import torch.nn as nn
import torch.nn.functional as F

class EnergyCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),         # 16x16

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),         # 8x8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        h = self.features(x)
        logits = self.classifier(h)
        # energy: scalar per sample
        logsumexp = torch.logsumexp(logits, dim=1)
        energy = -logsumexp
        return logits, energy


# Diffusion model

class SimpleUNet(nn.Module):
    """
    Very simplified UNet-like architecture for DDPM on CIFAR-10.
    In your actual code, you can paste the UNet from your Module 8 notebook.
    """
    def __init__(self, in_channels=3, base_channels=64):
        super().__init__()
        self.down1 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.up1 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.out = nn.Conv2d(base_channels, in_channels, 3, padding=1)

    def forward(self, x, t):
        # t can be embedded and added; for simplicity we ignore it here
        h1 = self.down1(x)
        h2 = self.down2(h1)
        h3 = self.up1(h2)
        eps_hat = self.out(h3)
        return eps_hat


def get_model(model_name: str):
    """
    Extend your existing get_model to include Energy and Diffusion.
    model_name: one of ["FCNN", "CNN", "EnhancedCNN", "VAE",
                        "GAN", "Energy", "Diffusion"]
    """
    model_name = model_name.lower()
    if model_name == "energy":
        return EnergyCNN()
    elif model_name == "diffusion":
        return SimpleUNet()
    # ... keep your existing branches for FCNN, CNN, EnhancedCNN, VAE, GAN ...
    else:
        raise ValueError(f"Unknown model name: {model_name}")
