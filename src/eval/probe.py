"""Linear probing et k-NN : tache aval = groupe d'age (enfant / ado / jeune adulte / adulte).
Evalue sur des identites JAMAIS vues (galerie). Yamina.
Lancer :  python -m src.eval.probe"""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from src.common.config import RESULTS
from src.common.io import load_split, load_emb, available_models


def age_group(age):
    return pd.cut(age, bins=[-1, 12, 17, 29, 200], labels=[0, 1, 2, 3]).astype(int)


def main():
    ytr, yte = age_group(load_split("train").age), age_group(load_split("gallery").age)
    rows = []
    for m in available_models():
        Xtr, Xte = load_emb(m, "train"), load_emb(m, "gallery")
        lin = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
        knn = KNeighborsClassifier(5, metric="cosine").fit(Xtr, ytr)
        rows.append({"model": m,
                     "linear_acc": accuracy_score(yte, lin.predict(Xte)),
                     "linear_f1": f1_score(yte, lin.predict(Xte), average="macro"),
                     "knn_acc": accuracy_score(yte, knn.predict(Xte))})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "probe_table.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
