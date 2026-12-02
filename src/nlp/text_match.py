"""Mise en relation des signalements : TF-IDF vs Sentence-Transformers. Maroua.
Contrat : match_reports(texte, k=5) -> [(report_id, score)]
Lancer l'evaluation :  python -m src.nlp.text_match"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.common.config import REPORTS, RESULTS

SBERT = "paraphrase-multilingual-MiniLM-L12-v2"       # gere arabe, francais, anglais


def load_reports():
    return pd.read_csv(REPORTS)


def embed_tfidf(texts):
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)


def embed_sbert(texts):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(SBERT).encode(list(texts), normalize_embeddings=True)


def sim_matrix(texts, method="tfidf"):
    if method == "tfidf":
        return cosine_similarity(embed_tfidf(texts))
    E = embed_sbert(texts)
    return E @ E.T


def precision_at_k(S, case_ids, k=5, langs=None, cross_only=False):
    """Part des k voisins qui appartiennent au meme dossier (case_id)."""
    S = S.copy()
    if cross_only:                                     # ne garder que les paires de langues differentes
        S[np.equal.outer(np.asarray(langs), np.asarray(langs))] = -np.inf
    np.fill_diagonal(S, -np.inf)
    top = np.argsort(-S, axis=1)[:, :k]
    c = np.asarray(case_ids)
    return float((c[top] == c[:, None]).mean())


def find_duplicates(df, S, thr=0.8):
    """Paires de signalements tres proches (doublons ou complementaires)."""
    i, j = np.where(np.triu(S, 1) >= thr)
    return [(df.report_id.iloc[a], df.report_id.iloc[b], float(S[a, b])) for a, b in zip(i, j)]


def match_reports(texte, k=5, method="tfidf"):
    df = load_reports()
    texts = df.text.tolist() + [texte]
    if method == "tfidf":
        X = embed_tfidf(texts)
        s = cosine_similarity(X[-1], X[:-1])[0]
    else:
        E = embed_sbert(texts)
        s = E[:-1] @ E[-1]
    top = np.argsort(-s)[:k]
    return [(df.report_id.iloc[i], float(s[i])) for i in top]


def main(methods=("tfidf", "sbert")):
    df = load_reports()
    rows = []
    for m in methods:
        S = sim_matrix(df.text.tolist(), m)
        rows.append({"method": m,
                     "P@3": precision_at_k(S, df.case_id, 3),
                     "P@3_cross_langue": precision_at_k(S, df.case_id, 3, df.lang, True)})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "nlp_table.csv", index=False)
    print(out.round(3))


if __name__ == "__main__":
    main(("tfidf",))                                   # ajouter "sbert" quand le modele est telecharge
