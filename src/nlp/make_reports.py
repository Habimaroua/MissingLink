"""Jeu de signalements SYNTHETIQUE (a declarer comme tel dans le rapport). Maroua.
Lancer :  USE_MOCKS=0 python -m src.nlp.make_reports
TODO : ajouter des modeles de phrases en ARABE (cle "ar") dans TEMPLATES et LANGS."""
import numpy as np
import pandas as pd
from src.common.config import REPORTS, SEED

LANGS = ["fr", "en"]                                   # + "ar" a ajouter
PLACES = {"Reghaia": (36.738, 3.342), "Bab Ezzouar": (36.717, 3.183),
          "Boumerdes": (36.767, 3.477), "Rouiba": (36.739, 3.281),
          "Dar El Beida": (36.714, 3.213), "Alger Centre": (36.754, 3.059)}
ITEMS = [("un pull", "a sweater"), ("une veste", "a jacket"),
         ("un t-shirt", "a t-shirt"), ("un cartable", "a backpack")]
COLORS = [("rouge", "red"), ("bleu", "blue"), ("noir", "black"), ("vert", "green")]
TEMPLATES = {
    "fr": ["Enfant d'environ {age} ans, portant {item} {color}, vu pres de {place}.",
           "J'ai croise un garcon de {age} ans avec {item} {color} a {place}.",
           "{place} : enfant de {age} ans environ, {item} {color}, semblait perdu."],
    "en": ["Child about {age} years old wearing {item} {color}, seen near {place}.",
           "I saw a boy around {age} with {item} {color} in {place}.",
           "{place}: a child of roughly {age}, {item} {color}, looked lost."],
}


def make_reports(n_cases=40, per_case=5):
    rng = np.random.default_rng(SEED)
    names = list(PLACES)
    rows = []
    for c in range(n_cases):
        age = int(rng.integers(3, 15))
        it, co = int(rng.integers(len(ITEMS))), int(rng.integers(len(COLORS)))
        place = names[int(rng.integers(len(names)))]
        t0 = pd.Timestamp("2026-12-01") + pd.Timedelta(hours=int(rng.integers(0, 24 * 7)))
        for k in range(per_case):
            lang = LANGS[int(rng.integers(len(LANGS)))]
            col = co if rng.random() > 0.2 else int(rng.integers(len(COLORS)))   # 20 % bruit
            idx = 0 if lang == "fr" else 1
            text = TEMPLATES[lang][int(rng.integers(3))].format(
                age=age + int(rng.integers(-1, 2)), item=ITEMS[it][idx],
                color=COLORS[col][idx], place=place)
            lat, lon = PLACES[place]
            rows.append((f"r{c:02d}_{k}", c, lang, text, place,
                         lat + rng.normal(0, 0.004), lon + rng.normal(0, 0.004),
                         t0 + pd.Timedelta(hours=float(rng.uniform(0, 36)))))
    df = pd.DataFrame(rows, columns=["report_id", "case_id", "lang", "text", "place",
                                     "lat", "lon", "timestamp"])
    df.to_csv(REPORTS, index=False)
    return df


if __name__ == "__main__":
    print(make_reports().head())
