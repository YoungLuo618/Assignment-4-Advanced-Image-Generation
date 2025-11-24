import torch
import matplotlib.pyplot as plt

@torch.no_grad()
def p_sample(model, x_t, t, cfg):
    betas = cfg.betas
    alphas = cfg.alphas
    alphas_cumprod = cfg.alphas_cumprod
    alphas_cumprod_prev = cfg.alphas_cumprod_prev

    beta_t = betas[t].view(-1, 1, 1, 1)
    alpha_t = alphas[t].view(-1, 1, 1, 1)
    alpha_bar_t = alphas_cumprod[t].view(-1, 1, 1, 1)
    alpha_bar_prev = alphas_cumprod_prev[t].view(-1, 1, 1, 1)

    eps_hat = model(x_t, t)
    # mean of posterior q(x_{t-1} | x_t, x_0)
    mean = (1 / torch.sqrt(alpha_t)) * (
        x_t - beta_t / torch.sqrt(1 - alpha_bar_t) * eps_hat
    )

    if (t == 0).all():
        return mean
    else:
        noise = torch.randn_like(x_t)
        sigma_t = torch.sqrt(
            (1 - alpha_bar_prev) / (1 - alpha_bar_t) * beta_t
        )
        return mean + sigma_t * noise


@torch.no_grad()
def generate_diffusion_samples(model, cfg, device="cpu",
                               num_samples=16, img_size=(3, 32, 32),
                               diffusion_steps=None, show=True):
    model.to(device)
    model.eval()

    if diffusion_steps is None:
        diffusion_steps = cfg.T
    T = diffusion_steps

    x_t = torch.randn((num_samples, *img_size), device=device)
    for step in reversed(range(T)):
        t = torch.full((num_samples,), step, device=device, dtype=torch.long)
        x_t = p_sample(model, x_t, t, cfg)

    # unnormalize back to [0,1] for plotting (assuming Normalize(0.5, 0.5))
    x = (x_t.clamp(-1, 1) + 1) / 2.0
    x = x.cpu()

    if show:
        n = int(num_samples ** 0.5)
        fig, axes = plt.subplots(n, n, figsize=(n, n))
        for i in range(num_samples):
            r, c = divmod(i, n)
            img = x[i].permute(1, 2, 0).numpy()
            axes[r, c].imshow(img)
            axes[r, c].axis("off")
        plt.tight_layout()
        plt.show()

    return x
