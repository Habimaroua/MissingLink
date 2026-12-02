"""Regroupement spatio-temporel + carte de chaleur. Maroua.
Lancer :  python -m src.nlp.cluster"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score
from src.common.config import FIGURES, RESULTS
from src.nlp.text_match import load_reports


def to_xyz(df, km_per_hour=0.05):
    """lat/lon -> km, temps -> 'km' equivalents. DBSCAN travaille dans cet espace."""
    lat0, lon0 = df.lat.mean(), df.lon.mean()
    x = (df.lon - lon0) * 111.32 * np.cos(np.radians(lat0))
    y = (df.lat - lat0) * 110.57
    h = (pd.to_datetime(df.timestamp) - pd.to_datetime(df.timestamp).min()).dt.total_seconds() / 3600
    return np.c_[x, y, h * km_per_hour]


def cluster_reports(df, eps_km=2.0, min_samples=3):
    return DBSCAN(eps=eps_km, min_samples=min_samples).fit_predict(to_xyz(df))


def heatmap(df, path=None):
    path = path or FIGURES / "heatmap.png"
    plt.figure(figsize=(6, 5))
    plt.hexbin(df.lon, df.lat, gridsize=25, cmap="Reds", mincnt=1)
    plt.colorbar(label="signalements")
    plt.xlabel("longitude"); plt.ylabel("latitude"); plt.title("Zones de recherche prioritaires")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    df = load_reports()
    lab = cluster_reports(df)
    ari = adjusted_rand_score(df.place, lab) if "place" in df else float("nan")
    print(f"clusters: {len(set(lab) - {-1})} | bruit: {(lab == -1).sum()} | ARI vs lieu: {ari:.3f}")
    pd.DataFrame({"report_id": df.report_id, "cluster": lab}).to_csv(RESULTS / "clusters.csv", index=False)
    heatmap(df)
