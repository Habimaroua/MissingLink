"""Baseline classique : HOG / LBP + z-score + PCA. Warda.
Lancer :  USE_MOCKS=0 python -m src.vision.baseline   (apres preprocess)"""
import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from src.common.config import ALIGNED, SEED
from src.common.io import load_split, save_emb, SPLIT_NAMES


def read_gray(image_id, size=112):
    img = cv2.imread(str(ALIGNED / f"{image_id}.jpg"), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(img, (size, size))


def hog_feat(g):
    return hog(g, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))


def lbp_feat(g, grid=7, P=8, R=1):
    lbp = local_binary_pattern(g, P, R, method="uniform")      # valeurs 0..P+1
    ch, cw = lbp.shape[0] // grid, lbp.shape[1] // grid
    feats = []
    for i in range(grid):
        for j in range(grid):
            cell = lbp[i * ch:(i + 1) * ch, j * cw:(j + 1) * cw]
            hist, _ = np.histogram(cell, bins=P + 2, range=(0, P + 2))
            feats.append(hist / cell.size)
    return np.concatenate(feats)


def run_baseline(kind="hog", n_comp=128):
    fn = {"hog": hog_feat, "lbp": lbp_feat}[kind]
    X = {s: np.stack([fn(read_gray(i)) for i in load_split(s).image_id])
         for s in SPLIT_NAMES}
    sc = StandardScaler().fit(X["train"])              # regle d'or : fit sur le TRAIN seulement
    pca = PCA(n_components=n_comp, random_state=SEED).fit(sc.transform(X["train"]))
    for s in SPLIT_NAMES:
        save_emb(kind, s, pca.transform(sc.transform(X[s])))


if __name__ == "__main__":
    run_baseline("hog")
    run_baseline("lbp")
