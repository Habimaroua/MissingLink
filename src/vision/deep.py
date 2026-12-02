"""Embeddings pre-entraines : ResNet50 (ImageNet) et ArcFace (InsightFace). Warda.
Lancer :  USE_MOCKS=0 python -m src.vision.deep   (apres preprocess)"""
import cv2
import numpy as np
import torch
import torchvision
from torchvision import transforms as T
from tqdm import tqdm
from src.common.config import ALIGNED
from src.common.io import load_split, save_emb, SPLIT_NAMES


def resnet50_embeddings(batch=64):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = torch.nn.Identity()                         # on garde les 2048 caracteristiques
    m.eval().to(dev)
    tf = T.Compose([T.ToPILImage(), T.Resize(224), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    for split in SPLIT_NAMES:
        ids, out = load_split(split).image_id.tolist(), []
        for i in tqdm(range(0, len(ids), batch), desc=f"resnet50 {split}"):
            imgs = [cv2.cvtColor(cv2.imread(str(ALIGNED / f"{k}.jpg")), cv2.COLOR_BGR2RGB)
                    for k in ids[i:i + batch]]
            x = torch.stack([tf(im) for im in imgs]).to(dev)
            with torch.no_grad():
                out.append(m(x).cpu().numpy())
        save_emb("resnet50", split, np.vstack(out))


def arcface_embeddings():
    from src.vision.preprocess import get_app
    rec = get_app().models["recognition"]              # ArcFace (w600k_r50), 512 dimensions
    for split in SPLIT_NAMES:
        ids = load_split(split).image_id.tolist()
        feats = [rec.get_feat(cv2.imread(str(ALIGNED / f"{k}.jpg")))[0]
                 for k in tqdm(ids, desc=f"arcface {split}")]
        save_emb("arcface", split, np.vstack(feats))


def adaface_embeddings():
    """OPTIONNEL : cloner github.com/mk-minchul/AdaFace, charger le checkpoint ir_50,
    appliquer le meme schema que arcface_embeddings(), puis save_emb('adaface', ...).
    Ajouter 'adaface' a MODELS dans config.py (avec accord des 3)."""
    raise NotImplementedError


if __name__ == "__main__":
    resnet50_embeddings()
    arcface_embeddings()
