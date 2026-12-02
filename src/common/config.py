"""Configuration commune aux 3 membres. NE PAS MODIFIER sans accord de tous.

USE_MOCKS=1 (defaut) : tout le code lit/ecrit dans les dossiers "mock" (faux fichiers).
USE_MOCKS=0          : tout le code lit/ecrit dans les dossiers "real" (vrais fichiers).
Ainsi, chacun teste son code seul, sans ecraser le travail des autres.
Lancer :  USE_MOCKS=0 python -m src.vision.baseline      (Windows : set USE_MOCKS=0)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
USE_MOCKS = os.environ.get("USE_MOCKS", "1") == "1"
_SUB = "mock" if USE_MOCKS else "real"

SPLITS = ROOT / "data" / _SUB / "splits"
REPORTS = ROOT / "data" / _SUB / "reports" / "reports.csv"
ALIGNED = ROOT / "data" / "aligned"            # visages alignes (crees par Warda)
EMB = ROOT / "outputs" / _SUB / "embeddings"
PAIRS = ROOT / "outputs" / _SUB / "pairs.csv"
RESULTS = ROOT / "outputs" / _SUB / "results"
FIGURES = ROOT / "outputs" / _SUB / "figures"

SEED = 42
MODELS = ["hog", "lbp", "resnet50", "arcface", "ae", "simclr"]
for _d in (SPLITS, REPORTS.parent, EMB, RESULTS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)
