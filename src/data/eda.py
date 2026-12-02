"""Analyse exploratoire : repartition des ages et des identites. Yamina."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from src.common.config import FIGURES, RESULTS
from src.common.io import load_split, SPLIT_NAMES

if __name__ == "__main__":
    df = pd.concat([load_split(s) for s in SPLIT_NAMES])
    df.groupby("split").agg(images=("image_id", "count"), identites=("identity", "nunique"),
                            age_moyen=("age", "mean")).to_csv(RESULTS / "dataset_stats.csv")
    for s, d in df.groupby("split"):
        plt.hist(d.age, bins=range(0, 105, 5), alpha=0.5, label=s)
    plt.xlabel("age"); plt.ylabel("images"); plt.legend()
    plt.savefig(FIGURES / "age_hist.png", dpi=150, bbox_inches="tight")
