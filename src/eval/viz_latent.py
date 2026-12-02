"""Visualisation PCA / UMAP d'un espace latent, couleur = groupe d'age. Yamina.
Lancer :  python -m src.eval.viz_latent"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from src.common.config import FIGURES, SEED
from src.common.io import load_split, load_emb
from src.eval.probe import age_group


def plot(model="ae", split="gallery"):
    X, g = load_emb(model, split), age_group(load_split(split).age)
    views = {"PCA": PCA(2, random_state=SEED).fit_transform(X)}
    try:
        import umap
        views["UMAP"] = umap.UMAP(random_state=SEED).fit_transform(X)
    except ImportError:
        pass
    fig, axes = plt.subplots(1, len(views), figsize=(5 * len(views), 4))
    for ax, (name, Z) in zip(np.atleast_1d(axes), views.items()):
        sc = ax.scatter(Z[:, 0], Z[:, 1], c=g, cmap="viridis", s=8)
        ax.set_title(f"{model} - {name}")
    fig.colorbar(sc, ax=axes, label="groupe d'age (0=enfant ... 3=adulte)")
    fig.savefig(FIGURES / f"latent_{model}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot("ae")
