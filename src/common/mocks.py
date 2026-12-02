"""Faux fichiers au bon format + fausses fonctions. Lancer :  python -m src.common.mocks
N'ecrit QUE dans les dossiers "mock" (jamais dans "real")."""
import numpy as np
import pandas as pd
from src.common.config import SPLITS, REPORTS, SEED, MODELS
from src.common.io import load_split, save_emb
from src.common.pairs import build_pairs

NOISE = {"hog": 2.6, "lbp": 2.6, "resnet50": 1.8, "arcface": 0.9, "ae": 2.2, "simclr": 1.6}


def make_splits(n_id=80):
    rng = np.random.default_rng(SEED)
    rows = []
    for i in range(n_id):
        ages = np.sort(rng.integers(1, 60, size=rng.integers(6, 14)))
        for j, a in enumerate(ages):
            rows.append((f"img_{i:03d}_{j:02d}", f"data/raw/mock/{i:03d}/{j:02d}.jpg",
                         f"id{i:03d}", int(a)))
    df = pd.DataFrame(rows, columns=["image_id", "path", "identity", "age"])
    ids = np.array(df["identity"].unique())
    rng.shuffle(ids)
    test_ids = set(ids[: int(0.3 * len(ids))])               # identites disjointes
    train = df[~df.identity.isin(test_ids)].assign(split="train")
    test = df[df.identity.isin(test_ids)]
    query = test.loc[test.groupby("identity")["age"].idxmin()].assign(split="query")
    gallery = test.drop(query.index).assign(split="gallery")
    for name, d in (("train", train), ("gallery", gallery), ("query", query)):
        d.reset_index(drop=True).to_csv(SPLITS / f"{name}.csv", index=False)


def make_embeddings(dim=128):
    rng = np.random.default_rng(SEED)
    centers = {}
    for s in ("train", "gallery", "query"):
        df = load_split(s)
        for i in df.identity.unique():
            if i not in centers:
                c = rng.normal(size=dim)
                centers[i] = c / np.linalg.norm(c)
    for s in ("train", "gallery", "query"):
        df = load_split(s)
        C = np.stack([centers[i] for i in df.identity])
        hard = 1 + 0.5 * (df.age.to_numpy() < 12)[:, None]      # enfants = plus difficile
        for m in MODELS:
            save_emb(m, s, C + hard * NOISE[m] * rng.normal(size=C.shape) / np.sqrt(dim))


def make_reports(n=60):
    if REPORTS.exists():
        return
    rng = np.random.default_rng(SEED)
    df = pd.DataFrame({"report_id": [f"r{i:03d}" for i in range(n)],
                       "case_id": rng.integers(0, 8, n), "lang": "fr",
                       "text": [f"Enfant vu pres du lieu {i % 6}" for i in range(n)],
                       "lat": 36.74 + rng.normal(0, 0.03, n),
                       "lon": 3.30 + rng.normal(0, 0.05, n),
                       "timestamp": pd.date_range("2026-12-01", periods=n, freq="45min")})
    df.to_csv(REPORTS, index=False)


# ---- fausses fonctions utilisees par app/dashboard.py en mode mock ----
def mock_search(image, k=5):
    g = load_split("gallery")
    idx = np.random.default_rng(0).choice(len(g), k, replace=False)
    scores = np.sort(np.random.default_rng(1).uniform(0.4, 0.9, k))[::-1]
    return [(g.image_id.iloc[i], float(s)) for i, s in zip(idx, scores)]


def mock_match_reports(texte, k=5):
    make_reports()
    r = pd.read_csv(REPORTS).head(k)
    return [(rid, float(0.9 - 0.1 * j)) for j, rid in enumerate(r.report_id)]


if __name__ == "__main__":
    make_splits(); make_embeddings(); make_reports()
    print(build_pairs().groupby("split").size())
