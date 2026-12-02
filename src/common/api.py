"""Les 2 fonctions que le dashboard appelle. Signatures FIXES (contrat).

search(image, k=5)        -> [(image_id, score), ...]   image = chemin ou PIL.Image
match_reports(texte, k=5) -> [(report_id, score), ...]
En mode mock : fausses reponses. En mode reel : vraies fonctions de Warda / Maroua.
"""
from src.common.config import USE_MOCKS


def search(image, k=5):
    if USE_MOCKS:
        from src.common.mocks import mock_search
        return mock_search(image, k)
    from src.vision.search import search as real_search          # Warda
    return real_search(image, k)


def match_reports(texte, k=5):
    if USE_MOCKS:
        from src.common.mocks import mock_match_reports
        return mock_match_reports(texte, k)
    from src.nlp.text_match import match_reports as real_match   # Maroua
    return real_match(texte, k)
