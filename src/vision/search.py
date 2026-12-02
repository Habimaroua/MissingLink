"""Moteur de recherche Top-K (FAISS). Contrat : search(image, k=5) -> [(image_id, score)]. Warda."""
import cv2
import faiss
import numpy as np
from src.common.io import load_split, load_emb
from src.vision.preprocess import align_face, center_resize, get_app

_cache = {}


def build_index(model="arcface"):
    G = np.ascontiguousarray(load_emb(model, "gallery"))
    index = faiss.IndexFlatIP(G.shape[1])              # produit scalaire = cosinus (L2-normalise)
    index.add(G)
    return index


def embed_query(img_bgr):
    crop = align_face(img_bgr)
    if crop is None:
        crop = center_resize(img_bgr)
    f = get_app().models["recognition"].get_feat(crop)[0]
    return (f / np.linalg.norm(f)).astype("float32")


def search(image, k=5):
    if "index" not in _cache:
        _cache["index"] = build_index("arcface")
        _cache["ids"] = load_split("gallery").image_id.tolist()
    if isinstance(image, str):
        img = cv2.imread(image)
    elif hasattr(image, "convert"):                    # PIL.Image
        img = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    else:
        img = image
    scores, idx = _cache["index"].search(embed_query(img)[None, :], k)
    return [(_cache["ids"][i], float(s)) for s, i in zip(scores[0], idx[0])]
