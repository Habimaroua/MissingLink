"""Ensembles sur les paires de visages : bagging (OOB), boosting, stacking (out-of-fold). Maroua.
Entree : outputs/<mock|real>/pairs.csv (Warda).  Lancer :  python -m src.ensemble.train_ensemble"""
import pandas as pd
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from src.common.config import PAIRS, RESULTS, SEED
from src.eval.metrics import tar_at_far

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


def evaluate(name, score, y):
    return {"model": name, "AUC": roc_auc_score(y, score),
            "TAR@FAR=1e-2": tar_at_far(score, y, 1e-2),
            "TAR@FAR=1e-1": tar_at_far(score, y, 1e-1)}


def main():
    P = pd.read_csv(PAIRS)
    feats = [c for c in P.columns if c.startswith("cos_")] + ["age_gap"]
    tr, te = P[P.split == "train"], P[P.split == "test"]
    Xtr, ytr, Xte, yte = tr[feats].values, tr.label.values, te[feats].values, te.label.values
    # plis par IDENTITE : une meme personne n'est jamais dans 2 plis (pas de fuite)
    folds = list(GroupKFold(5).split(Xtr, ytr, tr.identity1.values))

    models = {
        "bagging_RF": RandomForestClassifier(n_estimators=300, oob_score=True,
                                             n_jobs=-1, random_state=SEED),
        "adaboost": AdaBoostClassifier(n_estimators=200, random_state=SEED),
        "gradient_boosting": GradientBoostingClassifier(random_state=SEED),
    }
    if XGBClassifier is not None:
        models["xgboost"] = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                                          eval_metric="logloss", random_state=SEED)
    models["stacking_oof"] = StackingClassifier(
        estimators=list(models.items()), final_estimator=LogisticRegression(),
        cv=folds, stack_method="predict_proba")

    rows = []
    for c in [c for c in feats if c.startswith("cos_")]:          # references : modeles seuls
        rows.append(evaluate("seul:" + c, te[c].values, yte))
    for name, mdl in models.items():
        mdl.fit(Xtr, ytr)
        r = evaluate(name, mdl.predict_proba(Xte)[:, 1], yte)
        if hasattr(mdl, "oob_score_"):
            r["OOB_acc"] = mdl.oob_score_
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "ensemble_table.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
