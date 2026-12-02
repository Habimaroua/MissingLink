"""Detection + alignement des visages (InsightFace). Warda.
Lancer :  USE_MOCKS=0 python -m src.vision.preprocess
Sortie  : data/aligned/<image_id>.jpg (112x112) + <RESULTS>/quality.csv"""
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from src.common.config import ROOT, ALIGNED, RESULTS
from src.common.io import load_split, SPLIT_NAMES

_app = None


def get_app():
    global _app
    if _app is None:
        from insightface.app import FaceAnalysis
        _app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        _app.prepare(ctx_id=-1, det_size=(320, 320))      # ctx_id=0 si GPU
    return _app


def align_face(img_bgr, size=112):
    """Retourne le visage aligne (size x size) ou None si aucun visage detecte."""
    from insightface.utils import face_align
    h, w = img_bgr.shape[:2]
    if min(h, w) < 256:                                   # petites images : agrandir
        s = 256 / min(h, w)
        img_bgr = cv2.resize(img_bgr, None, fx=s, fy=s)
        h, w = img_bgr.shape[:2]
    p = int(0.25 * max(h, w))                             # marge : aide la detection
    img_bgr = cv2.copyMakeBorder(img_bgr, p, p, p, p, cv2.BORDER_CONSTANT)
    faces = get_app().get(img_bgr)
    if not faces:
        return None
    f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    return face_align.norm_crop(img_bgr, landmark=f.kps, image_size=size)


def center_resize(img_bgr, size=112):
    h, w = img_bgr.shape[:2]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return cv2.resize(img_bgr[y:y + s, x:x + s], (size, size))


def quality_score(img_bgr):
    """Variance du Laplacien : petit = image floue."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def run_preprocess():
    ALIGNED.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in SPLIT_NAMES:
        for r in tqdm(list(load_split(split).itertuples()), desc=split):
            img = cv2.imread(str(ROOT / r.path))
            missing = img is None
            if missing:
                crop, found = np.zeros((112, 112, 3), np.uint8), False
            else:
                crop = align_face(img)
                found = crop is not None
                if not found:
                    crop = center_resize(img)
            cv2.imwrite(str(ALIGNED / f"{r.image_id}.jpg"), crop)
            rows.append((r.image_id, found, missing, quality_score(crop)))
    pd.DataFrame(rows, columns=["image_id", "face_found", "missing", "blur"]).to_csv(
        RESULTS / "quality.csv", index=False)


if __name__ == "__main__":
    run_preprocess()
