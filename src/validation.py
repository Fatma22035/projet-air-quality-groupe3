"""Partie 2 : validation glissante, comparaison statistique, test final.

Validation glissante (walk-forward, « origine glissante »)
---------------------------------------------------------
Pour chaque mois M (un « pli ») :
* apprentissage sur TOUTES les lignes dont la cible t + H tombe au plus tard
  ``gap`` heures avant le début de M (fenêtre croissante) ;
* évaluation sur les lignes de M dont la cible t + H reste dans M.
C'est exactement ce qui se passerait en exploitation avec un ré-entraînement
mensuel : on ne prévoit jamais un mois avec un modèle qui l'a vu.

Le même mécanisme sert au test final, exécuté UNE SEULE FOIS sur le modèle
choisi (voir ``run_test_once``).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from . import config
from .imputation import diebold_mariano


def _rows(X: pd.DataFrame, y: pd.Series, t0, t1, horizon: int) -> pd.Index:
    """Instants t de [t0, t1] dont la cible t + H est dans [t0, t1], mesurée,
    avec toutes les variables définies."""
    t0, t1 = pd.Timestamp(t0), pd.Timestamp(t1)
    idx = X.index[(X.index >= t0) & (X.index <= t1 - pd.Timedelta(hours=horizon))]
    ok = y.loc[idx].notna() & X.loc[idx].notna().all(axis=1)
    return idx[ok.to_numpy()]


def monthly_folds(start: str, end: str) -> List[tuple]:
    """Plis mensuels [début, fin] entre ``start`` et ``end`` (le dernier est tronqué à ``end``)."""
    starts = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end), freq="MS")
    if len(starts) == 0 or starts[0] > pd.Timestamp(start):
        starts = starts.insert(0, pd.Timestamp(start))
    folds = []
    for i, s in enumerate(starts):
        e = (starts[i + 1] - pd.Timedelta(hours=1)) if i + 1 < len(starts) else pd.Timestamp(end)
        folds.append((s, min(e, pd.Timestamp(end))))
    return folds


def walk_forward(X: pd.DataFrame, y: pd.Series, candidates: Dict[str, dict], folds: List[tuple],
                 baseline_col: str = "no2_lag18", horizon: int = config.HORIZON,
                 gap_hours: int = config.GAP_HOURS, first_train: Optional[str] = None) -> pd.DataFrame:
    """Prévisions de chaque candidat sur chaque pli (fenêtre d'apprentissage croissante).

    ``candidates[nom] = {"factory": callable, "cols": [colonnes]}``.
    Retourne un tableau long : t, pli, y, et une colonne de prévision par candidat
    (plus la baseline ``no2_lag18``, qui ne s'entraîne pas).
    """
    first = X.index.min() if first_train is None else pd.Timestamp(first_train)
    out = []
    for k, (f0, f1) in enumerate(folds):
        train_end = f0 - pd.Timedelta(hours=gap_hours + 1)          # dernière CIBLE autorisée
        tr = _rows(X, y, first, train_end, horizon)
        ev = _rows(X, y, f0, f1, horizon)
        if len(ev) == 0 or len(tr) < 500:
            continue
        block = pd.DataFrame({"pli": f"{f0:%Y-%m}", "y": y.loc[ev],
                              "naïve saisonnière 24 h": X.loc[ev, baseline_col]}, index=ev)
        for name, spec in candidates.items():
            cols = spec["cols"]
            model = spec["factory"]()
            model.fit(X.loc[tr, cols], y.loc[tr])
            block[name] = model.predict(X.loc[ev, cols])
        block["n_train"] = len(tr)
        out.append(block)
    return pd.concat(out)


def fold_table(wf: pd.DataFrame, scale: float) -> pd.DataFrame:
    """MAE par pli et par méthode, plus la moyenne (toutes lignes confondues)."""
    methods = [c for c in wf.columns if c not in {"pli", "y", "n_train"}]
    err = wf[methods].sub(wf["y"], axis=0).abs()
    tab = err.groupby(wf["pli"]).mean()
    tab["n_points"] = wf.groupby("pli").size()
    tab.loc["TOUS LES PLIS"] = list(err.mean()) + [len(wf)]
    for m in methods:
        tab[f"MASE {m}"] = tab[m] / scale
    return tab


def dm_pairs(wf: pd.DataFrame, pairs: List[tuple], lag: int = 24) -> pd.DataFrame:
    """Diebold-Mariano (erreurs absolues appariées, Newey-West ``lag``) pour
    chaque paire (A, B). DM < 0 : A meilleur que B."""
    rows = []
    for a, b in pairs:
        ea, eb = (wf[a] - wf["y"]).to_numpy(), (wf[b] - wf["y"]).to_numpy()
        stat, p = diebold_mariano(ea, eb, lag=lag)
        rows.append({"A": a, "B": b, "MAE_A": np.abs(ea).mean(), "MAE_B": np.abs(eb).mean(),
                     "DM": round(stat, 2), "p_value": p,
                     "verdict": ("A meilleur" if stat < 0 else "B meilleur") if p < 0.05
                     else "pas de différence significative"})
    return pd.DataFrame(rows)


def block_bootstrap_ci(y: pd.Series, preds: Dict[str, pd.Series], scale: float,
                       baseline: str = "naïve saisonnière 24 h", block: int = 48,
                       n_boot: int = config.N_BOOT, seed: int = config.SEED,
                       peak_threshold: Optional[float] = None) -> pd.DataFrame:
    """IC à 95 % par bootstrap PAR BLOCS (blocs de ``block`` lignes consécutives,
    pour respecter l'autocorrélation des erreurs) : MAE, MASE, gain vs baseline,
    et MAE sur les pics (y >= ``peak_threshold``) si demandé."""
    rng = np.random.default_rng(seed)
    n = len(y)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, max(1, n - block + 1), size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    yv = y.to_numpy()
    abs_err = {m: np.abs(p.to_numpy() - yv) for m, p in preds.items()}
    base_boot = abs_err[baseline][idx].mean(axis=1)
    rows = []
    for m, e in abs_err.items():
        boot = e[idx].mean(axis=1)
        gain = 100 * (1 - boot / base_boot)
        row = {"methode": m, "MAE": e.mean(), "MAE_IC95_bas": np.percentile(boot, 2.5),
               "MAE_IC95_haut": np.percentile(boot, 97.5), "MASE": e.mean() / scale,
               "gain_vs_baseline_%": 100 * (1 - e.mean() / abs_err[baseline].mean()),
               "gain_IC95_bas": np.percentile(gain, 2.5), "gain_IC95_haut": np.percentile(gain, 97.5)}
        if peak_threshold is not None:
            pk = yv >= peak_threshold
            row[f"MAE_pics (y>={peak_threshold:.0f})"] = e[pk].mean() if pk.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("methode")