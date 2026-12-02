"""Lecture/ecriture des fichiers du contrat. Tout le monde utilise ces fonctions."""
import numpy as np
import pandas as pd
from src.common.config import SPLITS, EMB, MODELS

SPLIT_NAMES = ("train", "gallery", "query")


def load_split(name):
    """Colonnes : image_id, path, identity, age, split."""
    return pd.read_csv(SPLITS / f"{name}.csv")


def load_emb(model, split):
    """Matrice (N, d) float32, normalisee L2, meme ordre que splits/<split>.csv."""
    x = np.load(EMB / f"{model}_{split}.npy").astype("float32")
    assert len(x) == len(load_split(split)), f"{model}_{split}: longueur != split"
    return x


def save_emb(model, split, x):
    x = np.asarray(x, dtype="float32")
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    assert len(x) == len(load_split(split)), "une ligne par image du split, dans l'ordre"
    np.save(EMB / f"{model}_{split}.npy", x)


def available_models():
    return [m for m in MODELS
            if all((EMB / f"{m}_{s}.npy").exists() for s in SPLIT_NAMES)]
