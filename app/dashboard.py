"""Prototype de tableau de bord. Yamina.
Lancer :  streamlit run app/dashboard.py          (mode mock par defaut)
          USE_MOCKS=0 streamlit run app/dashboard.py   (vraies fonctions)"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import pandas as pd
import streamlit as st
from PIL import Image
from src.common.api import match_reports, search
from src.common.config import REPORTS, RESULTS, ROOT, USE_MOCKS
from src.common.io import load_split

st.set_page_config(page_title="MissingLink AI", layout="wide")
st.title("MissingLink AI - aide à la décision")
st.warning("Les résultats sont des PISTES (scores de similarité). Aucune identification "
           "automatique : chaque piste doit être validée par un opérateur habilité.")
if USE_MOCKS:
    st.info("Mode MOCK : résultats factices.")

tab1, tab2, tab3, tab4 = st.tabs(["Recherche de visage", "Signalements", "Carte", "Résultats"])

with tab1:
    up = st.file_uploader("Photo de référence", type=["jpg", "jpeg", "png"])
    k = st.slider("Nombre de pistes (Top-K)", 1, 10, 5)
    if up is not None:
        img = Image.open(up)
        st.image(img, width=200, caption="Requête")
        gal = load_split("gallery").set_index("image_id")
        cols = st.columns(k)
        for col, (iid, score) in zip(cols, search(img, k)):
            p = ROOT / gal.loc[iid, "path"]
            if p.exists():
                col.image(str(p), caption=f"{iid}\nscore {score:.2f}")
            else:
                col.metric(iid, f"{score:.2f}")

with tab2:
    txt = st.text_area("Description du signalement (arabe, français, anglais)")
    if st.button("Chercher des signalements proches") and txt:
        df = pd.read_csv(REPORTS).set_index("report_id")
        for rid, score in match_reports(txt, 5):
            st.write(f"**{rid}**  (score {score:.2f}) - {df.loc[rid, 'text']}")

with tab3:
    if REPORTS.exists():
        st.map(pd.read_csv(REPORTS)[["lat", "lon"]])

with tab4:
    for f in sorted(RESULTS.glob("*_table.csv")):
        st.subheader(f.stem)
        st.dataframe(pd.read_csv(f))
