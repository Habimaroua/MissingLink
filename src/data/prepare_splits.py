"""Scan AgeDB + FG-NET, metadonnees, split PAR IDENTITE. Yamina.
Placer les images dans data/raw/agedb/ et data/raw/fgnet/ (verifier les licences !).
Lancer :  USE_MOCKS=0 python -m src.data.prepare_splits
ADAPTER les regex si vos noms de fichiers sont differents."""
import re
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from src.common.config import ROOT, SPLITS, SEED, USE_MOCKS

RAW = ROOT / "data" / "raw"
AGEDB = re.compile(r"^(\d+)_(.+)_(\d+)_([mf])\.(jpg|png)$", re.I)   # ex : 0_MariaCallas_35_f.jpg
FGNET = re.compile(r"^(\d{3})a(\d{2})[a-z]?\.(jpg|png)$", re.I)     # ex : 001A02.JPG
FGNET_ALL_TEST = True        # True : FG-NET reserve au test (test inter-ages, jeu trop petit pour train)


def scan():
    rows = []
    for p in sorted((RAW / "agedb").rglob("*")):
        m = AGEDB.match(p.name)
        if m:
            rows.append(("agedb_" + p.stem, p.relative_to(ROOT).as_posix(),
                         "agedb_" + m.group(2), int(m.group(3))))
    for p in sorted((RAW / "fgnet").rglob("*")):
        m = FGNET.match(p.name)
        if m:
            rows.append(("fgnet_" + p.stem, p.relative_to(ROOT).as_posix(),
                         "fgnet_" + m.group(1), int(m.group(2))))
    df = pd.DataFrame(rows, columns=["image_id", "path", "identity", "age"])
    n = df.groupby("identity")["image_id"].transform("count")
    return df[n >= 2].reset_index(drop=True)            # il faut >= 2 images par identite


def make_splits(df):
    fg = df.identity.str.startswith("fgnet_")
    pool = df[~fg] if FGNET_ALL_TEST else df
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED)
    tr_idx, te_idx = next(gss.split(pool, groups=pool.identity))
    train = pool.iloc[tr_idx].assign(split="train")
    test = pool.iloc[te_idx]
    if FGNET_ALL_TEST:
        test = pd.concat([test, df[fg]])
    query = test.loc[test.groupby("identity")["age"].idxmin()].assign(split="query")  # + jeune = requete
    gallery = test.drop(query.index).assign(split="gallery")
    assert not set(train.identity) & set(test.identity), "FUITE : identite commune train/test"
    assert set(query.identity) <= set(gallery.identity)
    for name, d in (("train", train), ("gallery", gallery), ("query", query)):
        d.reset_index(drop=True).to_csv(SPLITS / f"{name}.csv", index=False)
        print(name, len(d), "images,", d.identity.nunique(), "identites")


if __name__ == "__main__":
    assert not USE_MOCKS, "Lancer avec USE_MOCKS=0"
    make_splits(scan())
