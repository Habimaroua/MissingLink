"""Analyse d'erreurs : Rank-1 selon l'ecart d'age + liste des echecs. Yamina.
Lancer :  python -m src.eval.error_analysis"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.common.config import FIGURES, RESULTS
from src.common.io import load_split, load_emb
from src.vision.distances import similarity_matrix


def analyse(model="arcface", measure="cosine"):
    qs, gs = load_split("query"), load_split("gallery")
    S = similarity_matrix(load_emb(model, "query"), load_emb(model, "gallery"), measure)
    top1 = S.argmax(1)
    ok = gs.identity.to_numpy()[top1] == qs.identity.to_numpy()
    # ecart d'age minimal entre la requete et une photo de la MEME personne dans la galerie
    gap = [np.abs(gs[gs.identity == q.identity].age - q.age).min() for q in qs.itertuples()]
    df = pd.DataFrame({"query_id": qs.image_id, "identity": qs.identity, "age": qs.age,
                       "gap": gap, "correct": ok, "top1_id": gs.image_id.to_numpy()[top1],
                       "top1_score": S.max(1)})
    df["gap_bin"] = pd.cut(df.gap, [-1, 5, 10, 20, 200], labels=["0-5", "6-10", "11-20", "20+"])
    tab = df.groupby("gap_bin", observed=True).agg(n=("correct", "size"), rank1=("correct", "mean"))
    tab.to_csv(RESULTS / f"errors_by_gap_{model}.csv")
    df[~df.correct].to_csv(RESULTS / f"failures_{model}.csv", index=False)
    tab.rank1.plot.bar(ylim=(0, 1), ylabel="Rank-1", xlabel="ecart d'age (ans)", title=model)
    plt.savefig(FIGURES / f"errors_by_gap_{model}.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(tab.round(3))


if __name__ == "__main__":
    analyse("arcface")
