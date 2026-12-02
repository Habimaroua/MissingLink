"""Tableau final : modele x mesure -> Rank-1, Rank-5, mAP.  Warda.
Lancer :  USE_MOCKS=0 python -m src.vision.run_all"""
import pandas as pd
from src.common.config import RESULTS
from src.common.io import load_split, load_emb, available_models
from src.eval.metrics import retrieval_metrics
from src.vision.distances import MEASURES, similarity_matrix


def main():
    qid, gid = load_split("query").identity, load_split("gallery").identity
    rows = []
    for m in available_models():
        Q, G, T = load_emb(m, "query"), load_emb(m, "gallery"), load_emb(m, "train")
        for meas in MEASURES:
            r = retrieval_metrics(similarity_matrix(Q, G, meas, train=T), qid, gid)
            rows.append({"model": m, "measure": meas, **r})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "retrieval_table.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
