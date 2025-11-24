# api/main.py
from fastapi import FastAPI
import torch

from helper_lib.data import get_cifar10_loaders
from helper_lib.model import get_model
from helper_lib.trainer import train_energy, train_diffusion, DiffusionConfig
from helper_lib.generator import generate_diffusion_samples

app = FastAPI()

device = "cuda" if torch.cuda.is_available() else "cpu"

# global state (for class activity; in production you'd persist to disk)
energy_model = None
diffusion_model = None
diff_cfg = None


@app.post("/train/energy")
def train_energy_endpoint(epochs: int = 5):
    global energy_model
    train_loader, _ = get_cifar10_loaders(batch_size=128)
    model = get_model("Energy")
    energy_model = train_energy(model, train_loader, device=device, epochs=epochs)
    torch.save(energy_model.state_dict(), "energy_cifar10.pt")
    return {"status": "ok", "epochs": epochs}


@app.post("/train/diffusion")
def train_diffusion_endpoint(epochs: int = 5, T: int = 1000):
    global diffusion_model, diff_cfg
    train_loader, _ = get_cifar10_loaders(batch_size=128)
    model = get_model("Diffusion")
    diffusion_model, diff_cfg = train_diffusion(
        model, train_loader, device=device, epochs=epochs, T=T
    )
    torch.save({
        "model": diffusion_model.state_dict(),
        "cfg": {
            "T": diff_cfg.T,
            "betas": diff_cfg.betas.cpu(),
        }
    }, "diffusion_cifar10.pt")
    return {"status": "ok", "epochs": epochs, "T": T}


@app.get("/generate/diffusion")
def generate_diffusion_endpoint(num_samples: int = 16):
    global diffusion_model, diff_cfg
    if diffusion_model is None or diff_cfg is None:
        raise RuntimeError("Diffusion model not trained yet.")
    imgs = generate_diffusion_samples(
        diffusion_model, diff_cfg, device=device,
        num_samples=num_samples, show=False
    )
    # For the class API, you might convert to list of base64 strings or save to files.
    # Here we'll just return the shape.
    return {"status": "ok", "num_samples": num_samples,
            "shape": list(imgs.shape)}
