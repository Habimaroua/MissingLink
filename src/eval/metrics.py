"""Metriques du projet. Responsable : Warda. Utilisees par tout le monde."""
import numpy as np


def retrieval_metrics(sims, q_ids, g_ids, ks=(1, 5)):
    """sims : (n_requetes, n_galerie), plus grand = plus similaire."""
    q_ids, g_ids = np.asarray(q_ids), np.asarray(g_ids)
    order = np.argsort(-sims, axis=1)
    hits = g_ids[order] == q_ids[:, None]          # (nq, ng) : la case est-elle la bonne identite ?
    hits = hits[hits.any(1)]                       # requetes qui ont au moins une bonne reponse
    res = {f"rank{k}": float(hits[:, :k].any(1).mean()) for k in ks}
    precision = hits.cumsum(1) / np.arange(1, hits.shape[1] + 1)
    res["mAP"] = float(((precision * hits).sum(1) / hits.sum(1)).mean())
    res["n_queries"] = int(len(hits))
    return res


def tar_at_far(scores, labels, far=1e-2):
    """TAR (taux d'acceptation vrais) a un taux de faux positifs fixe."""
    scores, labels = np.asarray(scores), np.asarray(labels)
    thr = np.quantile(scores[labels == 0], 1 - far)
    return float((scores[labels == 1] >= thr).mean())
