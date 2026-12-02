"""Autoencodeur convolutif : espace latent de 128 dimensions. Yamina.
Lancer :  USE_MOCKS=0 python -m src.data.autoencoder"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from src.common.config import FIGURES, SEED
from src.common.io import load_split, save_emb, SPLIT_NAMES
from src.data.imgs import load_rgb

SIZE = 64


class Faces(Dataset):
    def __init__(self, split):
        self.rows = list(load_split(split).itertuples())

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return torch.from_numpy(load_rgb(self.rows[i], SIZE)).permute(2, 0, 1).float() / 255


class AE(nn.Module):
    def __init__(self, z=128):
        super().__init__()
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU())
        d = lambda i, o: nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU())
        self.enc = nn.Sequential(c(3, 32), c(32, 64), c(64, 128), c(128, 256),
                                 nn.Flatten(), nn.Linear(256 * 4 * 4, z))
        self.fc = nn.Linear(z, 256 * 4 * 4)
        self.dec = nn.Sequential(d(256, 128), d(128, 64), d(64, 32),
                                 nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())

    def forward(self, x):
        z = self.enc(x)
        return self.dec(self.fc(z).view(-1, 256, 4, 4)), z


def train(epochs=30, bs=64, lr=1e-3):
    torch.manual_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, loader = AE().to(dev), DataLoader(Faces("train"), bs, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr)
    for ep in range(epochs):
        tot = 0.0
        for x in loader:
            x = x.to(dev)
            rec, _ = model(x)
            loss = nn.functional.mse_loss(rec, x)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(x)
        print(f"epoch {ep + 1}/{epochs}  mse={tot / len(loader.dataset):.5f}")
    return model.eval()


def export(model):
    dev = next(model.parameters()).device
    for s in SPLIT_NAMES:
        out = []
        with torch.no_grad():
            for x in DataLoader(Faces(s), 128):
                out.append(model(x.to(dev))[1].cpu().numpy())
        save_emb("ae", s, np.vstack(out))


if __name__ == "__main__":
    export(train())
