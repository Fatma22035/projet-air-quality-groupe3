"""Partie 2 : caractéristiques STRICTEMENT CAUSALES pour prévoir NO2(t + H).

Convention
----------
Chaque ligne est indexée par l'instant de prévision **t** :
* les colonnes de ``X`` n'utilisent que des valeurs connues à t (t, t-1, t-2, ...) ;
* la cible ``y`` est la valeur MESURÉE de NO2 à t + H (NaN si non mesurée).

Aucune fenêtre centrée : toutes les moyennes glissantes se terminent à t
(``rolling(w)`` de pandas prend les w dernières valeurs, t compris).
Seul le calendrier regarde t + H, ce qui est légitime : l'heure et le jour
de l'instant visé sont connus à l'avance.

Les variables sont rangées par GROUPES pour l'ablation (§4 du notebook).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from . import config
from . import imputation as imp

SENSORS = ["PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)", "PT08.S5(O3)"]
METEO = ["T", "RH", "AH"]
OTHER_GT = ["CO(GT)", "NOx(GT)", "C6H6(GT)"]

GROUP_ORDER = ["lags_courts", "lags_saisonniers", "stats_glissantes", "calendrier",
               "indicateurs_manque", "capteurs_bruts", "capteurs_relatifs", "meteo",
               "autres_polluants"]


def _short(col: str) -> str:
    """'PT08.S4(NO2)' -> 'S4', 'CO(GT)' -> 'CO', 'T' -> 'T'."""
    if col.startswith("PT08."):
        return col.split(".")[1].split("(")[0]
    return col.split("(")[0]


def causal_inputs(df: pd.DataFrame, target: str = config.TARGET) -> pd.DataFrame:
    """Entrées imputées de façon causale (recommandation de la partie 1) :

    * NO2 : filtre de Kalman + capteurs (``kalman_exog_filter``) + indicateur ;
    * capteurs, météo, autres polluants : ffill (dernière valeur connue).

    Paramètres de Kalman appris jusqu'à TRAIN_END : aucune fuite.
    """
    no2 = imp.impute_online(df, "kalman_exog_filter", [target], indicator=True)
    others = [c for c in SENSORS + METEO + OTHER_GT if c in df.columns]
    rest = imp.impute_online(df, "ffill", others)
    out = rest[others].copy()
    out[target] = no2[target]
    out[f"{target}_manquant"] = no2[f"{target}_manquant"]
    return out


def make_target(y_obs: pd.Series, horizon: int = config.HORIZON) -> pd.Series:
    """Cible indexée à l'instant de prévision t : NO2 MESURÉ à t + H."""
    return y_obs.shift(-horizon).rename(f"y_t+{horizon}")


def build_features(inp: pd.DataFrame, target: str = config.TARGET,
                   horizon: int = config.HORIZON) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Construit X (une ligne par instant t) et le dictionnaire groupe -> colonnes."""
    idx = inp.index
    y = inp[target]
    cols: Dict[str, pd.Series] = {}
    groups: Dict[str, List[str]] = {g: [] for g in GROUP_ORDER}

    def add(group: str, name: str, values) -> None:
        cols[name] = pd.Series(np.asarray(values, dtype=float), index=idx)
        groups[group].append(name)

    # 1. Lags courts : ce qui vient de se passer
    for L in [0, 1, 2, 3, 6, 12]:
        add("lags_courts", f"no2_lag{L}", y.shift(L))

    # 2. Lags saisonniers : même heure que la CIBLE, hier / avant-hier / la semaine dernière
    #    t + H - 24 = t - 18 ; t + H - 48 = t - 42 ; t + H - 168 = t - 162
    for L in [24 - horizon, 48 - horizon, 168 - horizon]:
        add("lags_saisonniers", f"no2_lag{L}", y.shift(L))
    add("lags_saisonniers", "no2_lag24", y.shift(24))

    # 3. Statistiques glissantes qui SE TERMINENT à t (jamais centrées)
    for w in [3, 6, 24, 168]:
        add("stats_glissantes", f"no2_moy{w}h", y.rolling(w, min_periods=max(1, w // 2)).mean())
    add("stats_glissantes", "no2_std24h", y.rolling(24, min_periods=12).std())
    add("stats_glissantes", "no2_diff1h", y - y.shift(1))
    add("stats_glissantes", "no2_diff24h", y - y.shift(24))

    # 4. Calendrier de l'instant VISÉ (t + H) : connu à l'avance
    tau = idx + pd.Timedelta(hours=horizon)
    hour, dow = tau.hour.to_numpy(), tau.dayofweek.to_numpy()
    add("calendrier", "heure_cible_sin", np.sin(2 * np.pi * hour / 24))
    add("calendrier", "heure_cible_cos", np.cos(2 * np.pi * hour / 24))
    add("calendrier", "jour_cible_sin", np.sin(2 * np.pi * dow / 7))
    add("calendrier", "jour_cible_cos", np.cos(2 * np.pi * dow / 7))
    add("calendrier", "week_end_cible", (dow >= 5).astype(int))
    # NB : pas de « mois » : le train (mars-nov.) ne contient aucun mois d'hiver.

    # 5. Indicateurs de manque (un trou est une information)
    m = inp[f"{target}_manquant"]
    add("indicateurs_manque", "no2_manquant", m)
    add("indicateurs_manque", "no2_manquant_24h", m.rolling(24, min_periods=1).sum())

    # 6. Capteurs PT08 : niveaux bruts (sensibles à la dérive) ...
    for c in SENSORS:
        add("capteurs_bruts", _short(c), inp[c])
    # 7. ... et versions RELATIVES (robustes à une dérive lente de ligne de base)
    for c in SENSORS:
        x = inp[c]
        mu = x.rolling(168, min_periods=48).mean()
        sd = x.rolling(168, min_periods=48).std()
        add("capteurs_relatifs", f"{_short(c)}_diff24h", x - x.shift(24))
        add("capteurs_relatifs", f"{_short(c)}_z7j", ((x - mu) / sd).replace([np.inf, -np.inf], np.nan))

    # 8. Météo
    for c in METEO:
        add("meteo", c, inp[c])
    add("meteo", "T_diff24h", inp["T"] - inp["T"].shift(24))

    # 9. Autres polluants de référence (même analyseur que NO2 pour NOx)
    for c in OTHER_GT:
        add("autres_polluants", _short(c), inp[c])

    X = pd.DataFrame(cols, index=idx)
    groups = {g: v for g, v in groups.items() if v}
    return X, groups


def assemble(X: pd.DataFrame, y_target: pd.Series, block: pd.DataFrame,
             horizon: int = config.HORIZON) -> Tuple[pd.DataFrame, pd.Series]:
    """Lignes utilisables d'un bloc (train, val ou test) :

    * l'instant t ET sa cible t + H sont dans le bloc (aucune cible hors bloc) ;
    * la cible est mesurée (jamais imputée) ;
    * toutes les variables sont définies (début de série : lags indisponibles).
    """
    last_t = block.index.max() - pd.Timedelta(hours=horizon)
    idx = block.index[block.index <= last_t]
    Xb, yb = X.loc[idx], y_target.loc[idx]
    ok = yb.notna() & Xb.notna().all(axis=1)
    return Xb[ok], yb[ok]


def causality_check(inp: pd.DataFrame, X_full: pd.DataFrame, times, **kw) -> pd.DataFrame:
    """Pour chaque t : features calculées avec inp[:t] == features calculées
    avec toute la série ? (aucune variable ne doit dépendre du futur)."""
    rows = []
    for t in times:
        X_part, _ = build_features(inp.loc[:t], **kw)
        a, b = X_part.loc[t], X_full.loc[t]
        both = a.notna() & b.notna()
        diff = float((a[both] - b[both]).abs().max()) if both.any() else 0.0
        rows.append({"t": t, "ecart_max": diff,
                     "nan_differents": int((a.isna() != b.isna()).sum())})
    out = pd.DataFrame(rows).set_index("t")
    out["causal"] = (out["ecart_max"] < 1e-9) & (out["nan_differents"] == 0)
    return out