"""Partie 2 : modèles de prévision de NO2(t + H) et ablation.

Deux modèles, du plus simple au plus riche :

* ``ridge`` : régression linéaire régularisée (variables standardisées) ;
  la force de régularisation alpha est choisie par validation croisée
  TEMPORELLE à l'intérieur du train (``TimeSeriesSplit`` avec gap).
* ``gbm``   : gradient boosting sur histogrammes (scikit-learn), perte
  absolue (on évalue en MAE) ; hyperparamètres fixés a priori, SANS early
  stopping (celui de scikit-learn tire une validation aléatoire : fuite).

Tous les modèles sont ajustés sur le TRAIN seulement et comparés sur la
VALIDATION. Le test n'est jamais lu ici.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config


def make_ridge():
    cv = TimeSeriesSplit(n_splits=5, gap=config.GAP_HOURS)
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25), cv=cv))


def make_gbm(seed: int = config.SEED):
    return HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.05, max_iter=400, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=seed)


MODELS: Dict[str, Callable] = {"ridge": make_ridge, "gbm": make_gbm}


def fit_predict(factory: Callable, X_tr: pd.DataFrame, y_tr: pd.Series,
                X_ev: pd.DataFrame, cols: Optional[List[str]] = None):
    """Ajuste un modèle neuf sur le train et prédit X_ev. Renvoie (modèle, prévisions)."""
    cols = list(X_tr.columns) if cols is None else cols
    model = factory()
    model.fit(X_tr[cols], y_tr)
    return model, pd.Series(model.predict(X_ev[cols]), index=X_ev.index)


def scores(y_true: pd.Series, y_pred: pd.Series, scale: float) -> dict:
    """MAE et MASE sur les instants où la cible est mesurée (déjà garanti par assemble)."""
    ok = y_true.notna() & y_pred.notna()
    mae = float((y_true[ok] - y_pred[ok]).abs().mean())
    return {"n": int(ok.sum()), "MAE": mae, "MASE": mae / scale}


def compare(X_tr, y_tr, X_va, y_va, scale: float, baseline_col: str = "no2_lag18",
            models: Optional[Dict[str, Callable]] = None):
    """Baseline et modèles sur EXACTEMENT les mêmes lignes de validation.

    La baseline naïve saisonnière 24 h vaut y(t - 18), c'est-à-dire la colonne
    ``no2_lag18`` de X : même formule qu'au §2, mêmes lignes que les modèles.
    """
    models = MODELS if models is None else models
    preds = {"naïve saisonnière 24 h": X_va[baseline_col]}
    rows, fitted = [], {}
    base_tr = scores(y_tr, X_tr[baseline_col], scale)
    rows.append({"modele": "naïve saisonnière 24 h", "MAE_train": base_tr["MAE"],
                 **{k + "_val": v for k, v in scores(y_va, preds["naïve saisonnière 24 h"], scale).items()}})
    for name, factory in models.items():
        m, p_va = fit_predict(factory, X_tr, y_tr, X_va)
        p_tr = pd.Series(m.predict(X_tr), index=X_tr.index)
        fitted[name], preds[name] = m, p_va
        rows.append({"modele": name, "MAE_train": scores(y_tr, p_tr, scale)["MAE"],
                     **{k + "_val": v for k, v in scores(y_va, p_va, scale).items()}})
    tab = pd.DataFrame(rows).set_index("modele")
    base = tab.loc["naïve saisonnière 24 h", "MAE_val"]
    tab["gain_vs_baseline_%"] = 100 * (1 - tab["MAE_val"] / base)
    return tab, preds, fitted


def ablation_variants(groups: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """Jeux de variables à RETIRER : un par groupe, plus des variantes ciblées."""
    v = {f"sans {g}": cols for g, cols in groups.items()}
    v["sans aucun capteur PT08 (bruts + relatifs)"] = (groups.get("capteurs_bruts", [])
                                                       + groups.get("capteurs_relatifs", []))
    v["sans capteurs, météo ni autres polluants (NO2 + calendrier seuls)"] = (
        groups.get("capteurs_bruts", []) + groups.get("capteurs_relatifs", [])
        + groups.get("meteo", []) + groups.get("autres_polluants", []))
    return v


def ablation(factory: Callable, X_tr, y_tr, X_va, y_va, groups: Dict[str, List[str]],
             scale: float) -> pd.DataFrame:
    """Retire chaque jeu de variables, ré-ajuste sur le train, mesure la MAE de
    validation. delta_MAE > 0 : le jeu retiré était UTILE (l'erreur augmente)."""
    all_cols = list(X_tr.columns)
    _, p_full = fit_predict(factory, X_tr, y_tr, X_va)
    ref = scores(y_va, p_full, scale)["MAE"]
    rows = [{"variante": "modèle complet", "n_variables": len(all_cols), "MAE_val": ref, "delta_MAE": 0.0}]
    for name, drop in ablation_variants(groups).items():
        keep = [c for c in all_cols if c not in set(drop)]
        _, p = fit_predict(factory, X_tr, y_tr, X_va, keep)
        mae = scores(y_va, p, scale)["MAE"]
        rows.append({"variante": name, "n_variables": len(keep), "MAE_val": mae, "delta_MAE": mae - ref})
    out = pd.DataFrame(rows).set_index("variante")
    out["MASE_val"] = out["MAE_val"] / scale
    return out


def mae_by_hour(y_true: pd.Series, preds: Dict[str, pd.Series], horizon: int = config.HORIZON) -> pd.DataFrame:
    """MAE par heure de la CIBLE (t + H) : où chaque méthode se trompe-t-elle ?"""
    hour = (y_true.index + pd.Timedelta(hours=horizon)).hour
    return pd.DataFrame({name: (y_true - p).abs().groupby(hour).mean() for name, p in preds.items()})