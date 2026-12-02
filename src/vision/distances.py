"""6 mesures du cours (chap. Mesures de similarite). Retourne toujours une SIMILARITE
(plus grand = plus proche) ; les distances sont donc passees en negatif. Warda."""
import numpy as np
from scipy.spatial.distance import cdist

MEASURES = ["cosine", "dot", "euclidean", "manhattan", "mahalanobis", "pearson"]


def similarity_matrix(Q, G, measure="cosine", train=None):
    if measure == "cosine":
        Qn = Q / np.linalg.norm(Q, axis=1, keepdims=True)
        Gn = G / np.linalg.norm(G, axis=1, keepdims=True)
        return Qn @ Gn.T
    if measure == "dot":
        return Q @ G.T
    if measure == "euclidean":
        return -cdist(Q, G, "euclidean")
    if measure == "manhattan":
        return -cdist(Q, G, "cityblock")
    if measure == "pearson":                       # cosinus apres centrage de chaque vecteur
        return similarity_matrix(Q - Q.mean(1, keepdims=True),
                                 G - G.mean(1, keepdims=True), "cosine")
    if measure == "mahalanobis":                   # covariance estimee sur le TRAIN seulement
        cov = np.cov(train.T) + 1e-3 * np.eye(train.shape[1])
        return -cdist(Q, G, "mahalanobis", VI=np.linalg.inv(cov))
    raise ValueError(measure)
