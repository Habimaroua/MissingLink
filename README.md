# MissingLink AI - Projet RF (M2 I2A, UMBB)

Recherche de visages d'enfants inter-ages (CBIR Top-K), NLP des signalements, ensembles, dashboard.
Voir le guide PDF pour les roles (Warda / Maroua / Yamina) et l'ordre des commandes.

    pip install -r requirements.txt
    python -m src.common.mocks        # faux fichiers pour tester son code (USE_MOCKS=1 par defaut)
    USE_MOCKS=0 python -m ...         # vrais fichiers (Windows : set USE_MOCKS=0)
    streamlit run app/dashboard.py
