"""SimCLR minimal (apprentissage auto-supervise, SANS etiquettes). Yamina.
Entrainement sur le TRAIN seulement. GPU recommande.
Lancer :  USE_MOCKS=0 python -m src.data.simclr"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from src.common.config import SEED
from src.common.io import load_split, save_emb, SPLIT_NAMES
from src.data.imgs import load_rgb

SIZE = 112
AUG = T.Compose([T.ToPILImage(), T.RandomResizedCrop(SIZE, scale=(0.5, 1.0)),
                 T.RandomHorizontalFlip(), T.ColorJitter(0.4, 0.4, 0.4, 0.1),
                 T.RandomGrayscale(0.2), T.GaussianBlur(5), T.ToTensor()])
PLAIN = T.Compose([T.ToPILImage(), T.ToTensor()])


class Views(Dataset):
    def __init__(self, split, two_views=True):
        self.rows, self.two = list(load_split(split).itertuples()), two_views

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img = load_rgb(self.rows[i], SIZE)
        return (AUG(img), AUG(img)) if self.two else PLAIN(img)


def nt_xent(z1, z2, tau=0.2):
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.T / tau
    sim.fill_diagonal_(float("-inf"))                   # une vue ne se compare pas a elle-meme
    n = z1.size(0)
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, targets)                # la bonne reponse = l'autre vue


def train(epochs=50, bs=128, lr=3e-4):
    torch.manual_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = torchvision.models.resnet18(weights=None)
    backbone.fc = nn.Identity()
    head = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 64))
    model = nn.Sequential(backbone, head).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr)
    loader = DataLoader(Views("train"), bs, shuffle=True, drop_last=True)
    for ep in range(epochs):
        tot = 0.0
        for v1, v2 in loader:
            loss = nt_xent(model(v1.to(dev)), model(v2.to(dev)))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        print(f"epoch {ep + 1}/{epochs}  loss={tot / len(loader):.4f}")
    return backbone.eval()


def export(backbone):
    dev = next(backbone.parameters()).device
    for s in SPLIT_NAMES:
        out = []
        with torch.no_grad():
            for x in DataLoader(Views(s, two_views=False), 128):
                out.append(backbone(x.to(dev)).cpu().numpy())
        save_emb("simclr", s, np.vstack(out))


if __name__ == "__main__":
    export(train())
