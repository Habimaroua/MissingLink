"""Chargement d'images pour AE / SimCLR. Utilise le visage aligne s'il existe, sinon l'image brute."""
import cv2
from src.common.config import ALIGNED, ROOT


def load_rgb(row, size):
    p = ALIGNED / f"{row.image_id}.jpg"
    img = cv2.imread(str(p if p.exists() else ROOT / row.path))
    if img is None:
        raise FileNotFoundError(row.path)
    return cv2.cvtColor(cv2.resize(img, (size, size)), cv2.COLOR_BGR2RGB)
