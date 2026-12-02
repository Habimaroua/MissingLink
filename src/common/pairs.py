"""Construit outputs/<mock|real>/pairs.csv a partir des splits + embeddings.

Colonnes : split(train|test), id1, id2, identity1, identity2, label(1=meme personne),
           age_gap, cos_<modele> pour chaque modele disponible.
Responsable : Warda (Maroua l'utilise). Meme code en mode mock et en mode reel.
"""
import numpy as np
import pandas as pd
from src.common.config import PAIRS, SEED
from src.common.io import load_split, load_emb, available_models


def build_pairs(n_pos=3000, n_neg=3000, seed=SEED):
    rng = np.random.default_rng(seed)
    models = available_models()
    out_all = []
    for tag, parts in (("train", ["train"]), ("test", ["gallery", "query"])):
        df = pd.concat([load_split(p) for p in parts], ignore_index=True)
        E = {m: np.vstack([load_emb(m, p) for p in parts]) for m in models}
        ident, age = df["identity"].to_numpy(), df["age"].to_numpy()
        by_id = df.groupby("identity").indices          # identite -> indices des lignes
        multi = [i for i, ix in by_id.items() if len(ix) >= 2]
        a_l, b_l, y_l = [], [], []
        for _ in range(n_pos):                           # paires positives
            i = multi[rng.integers(len(multi))]
            a, b = rng.choice(by_id[i], 2, replace=False)
            a_l.append(a); b_l.append(b); y_l.append(1)
        for _ in range(n_neg):                           # paires negatives
            a, b = rng.integers(len(df), size=2)
            while ident[a] == ident[b]:
                b = rng.integers(len(df))
            a_l.append(a); b_l.append(b); y_l.append(0)
        a, b = np.array(a_l), np.array(b_l)
        ids = df["image_id"].to_numpy()
        out = pd.DataFrame({"split": tag, "id1": ids[a], "id2": ids[b],
                            "identity1": ident[a], "identity2": ident[b],
                            "label": y_l, "age_gap": np.abs(age[a] - age[b])})
        for m in models:
            out[f"cos_{m}"] = (E[m][a] * E[m][b]).sum(1)
        out_all.append(out)
    res = pd.concat(out_all, ignore_index=True)
    res.to_csv(PAIRS, index=False)
    return res


if __name__ == "__main__":
    print(build_pairs().groupby("split").size())
