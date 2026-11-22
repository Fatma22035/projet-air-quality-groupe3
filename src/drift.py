"""Partie 1 (Ahmedou) · Tâche 5 : dérive des capteurs de gaz sur un an.

Idée : un capteur à oxyde métallique (PT08.*) ne mesure pas directement la
concentration ; on le *calibre* contre l'analyseur de référence (colonnes GT).
Si la relation capteur -> référence apprise sur les premiers mois se dégrade
avec le temps, le capteur dérive (vieillissement, encrassement, sensibilité à
T / RH qui change avec la saison).

Protocole
---------
1. ``fit_calibration`` : régression linéaire ajustée sur mars-avril 2004
   seulement (``config.DRIFT_FIT_END``), avec ou sans correction T / RH.
2. ``monthly_drift`` : on applique cette calibration FIGÉE à tous les mois
   suivants et on suit mois par mois le biais, la MAE et la pente d'une
   régression simple refaite sur le mois seul (avec IC à 95 %).
3. ``rolling_recalibration`` : calibration causale ré-estimée chaque semaine
   sur les 30 derniers jours ; si elle bat nettement la calibration figée,
   c'est que la relation a bougé (et c'est la parade pratique).

Deux relations sont étudiées :
* ``NO2(GT) ~ PT08.S4(NO2)`` (la cible du projet) ;
* ``log NOx(GT) ~ log PT08.S3(NOx)`` (capteur NOx, réponse inverse : la
  résistance baisse quand NOx monte, d'où le log-log).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from . import config


@dataclass
class Relation:
    name: str
    sensor: str
    target: str
    log: bool = False
    extra: List[str] = field(default_factory=list)   # covariables (T, RH)

    def design(self, df: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        X["capteur"] = np.log(df[self.sensor]) if self.log else df[self.sensor]
        for c in self.extra:
            X[c] = df[c]
        return X

    def response(self, df: pd.DataFrame) -> pd.Series:
        return np.log(df[self.target]) if self.log else df[self.target]

    def back(self, z):
        return np.exp(z) if self.log else z


RELATIONS = [
    Relation("NO2 ~ PT08.S4", "PT08.S4(NO2)", "NO2(GT)"),
    Relation("NO2 ~ PT08.S4 + T + RH", "PT08.S4(NO2)", "NO2(GT)", extra=["T", "RH"]),
    Relation("log NOx ~ log PT08.S3", "PT08.S3(NOx)", "NOx(GT)", log=True),
    Relation("log NOx ~ log PT08.S3 + T + RH", "PT08.S3(NOx)", "NOx(GT)", log=True, extra=["T", "RH"]),
]


def _ols(X: pd.DataFrame, y: pd.Series):
    import statsmodels.api as sm
    ok = X.notna().all(axis=1) & y.notna() & np.isfinite(y)
    return sm.OLS(y[ok], sm.add_constant(X[ok], has_constant="add")).fit()


def fit_calibration(df: pd.DataFrame, rel: Relation, fit_end: str = config.DRIFT_FIT_END):
    d = df.loc[:fit_end]
    return _ols(rel.design(d), rel.response(d))


def predict(model, df: pd.DataFrame, rel: Relation) -> pd.Series:
    import statsmodels.api as sm
    X = sm.add_constant(rel.design(df), has_constant="add")
    z = pd.Series(np.asarray(X.to_numpy() @ model.params.to_numpy()), index=df.index)
    return rel.back(z)


def monthly_drift(df: pd.DataFrame, rel: Relation, fit_end: str = config.DRIFT_FIT_END) -> pd.DataFrame:
    """Suivi mois par mois de la calibration figée (ajustée jusqu'à ``fit_end``)."""
    model = fit_calibration(df, rel, fit_end)
    pred = predict(model, df, rel)
    obs = df[rel.target]
    month = df.index.to_period("M")
    rows = []
    for m, idx in df.groupby(month).groups.items():
        o, p = obs.loc[idx], pred.loc[idx]
        ok = o.notna() & p.notna()
        if ok.sum() < 48:
            continue
        g = df.loc[idx][ok]
        # pente du mois seul (régression simple capteur -> cible, mêmes unités)
        simple = Relation("s", rel.sensor, rel.target, rel.log)
        fit = _ols(simple.design(g), simple.response(g))
        lo, hi = fit.conf_int().loc["capteur"]
        rows.append({
            "mois": str(m), "n": int(ok.sum()),
            "phase": "calibration" if m.end_time <= pd.Timestamp(fit_end) + pd.Timedelta(hours=1) else "suivi",
            "MAE": float((p[ok] - o[ok]).abs().mean()),
            "biais_moyen (pred - obs)": float((p[ok] - o[ok]).mean()),
            "MAE_relative_%": float(100 * (p[ok] - o[ok]).abs().mean() / o[ok].mean()),
            "corr_capteur_cible": float(np.corrcoef(simple.design(g)["capteur"], simple.response(g))[0, 1]),
            "pente_du_mois": float(fit.params["capteur"]), "pente_ic95_bas": float(lo), "pente_ic95_haut": float(hi),
            "moyenne_capteur": float(g[rel.sensor].mean()), "moyenne_cible": float(o[ok].mean()),
        })
    out = pd.DataFrame(rows).set_index("mois")
    ref = model.params["capteur"]
    out["pente_calibration_initiale"] = ref
    return out


def rolling_recalibration(df: pd.DataFrame, rel: Relation, window_days: int = 30,
                          step_days: int = 7, start: str = config.DRIFT_FIT_END) -> pd.Series:
    """Prédictions d'une calibration CAUSALE : chaque semaine, on ré-estime la
    relation sur les ``window_days`` jours précédents et on prédit la semaine
    suivante (aucune donnée future)."""
    preds = []
    t = pd.Timestamp(start) + pd.Timedelta(hours=1)
    end = df.index.max()
    while t <= end:
        hist = df.loc[t - pd.Timedelta(days=window_days): t - pd.Timedelta(hours=1)]
        nxt = df.loc[t: t + pd.Timedelta(days=step_days) - pd.Timedelta(hours=1)]
        X, y = rel.design(hist), rel.response(hist)
        if (X.notna().all(axis=1) & y.notna()).sum() >= 72:
            preds.append(predict(_ols(X, y), nxt, rel))
        t += pd.Timedelta(days=step_days)
    return pd.concat(preds) if preds else pd.Series(dtype=float)


def compare_fixed_vs_rolling(df: pd.DataFrame, rel: Relation) -> pd.DataFrame:
    """MAE mensuelle : calibration figée vs re-calibration glissante causale."""
    fixed = predict(fit_calibration(df, rel), df, rel)
    roll = rolling_recalibration(df, rel).reindex(df.index)
    obs = df[rel.target]
    after = df.index > pd.Timestamp(config.DRIFT_FIT_END)
    ok = after & obs.notna() & fixed.notna() & roll.notna()
    m = df.index.to_period("M")[ok]
    tab = pd.DataFrame({
        "MAE_calibration_figee": (fixed[ok] - obs[ok]).abs().groupby(m).mean(),
        "MAE_recalibration_30j": (roll[ok] - obs[ok]).abs().groupby(m).mean(),
    })
    tab.index = tab.index.astype(str)
    tab["gain_%"] = 100 * (1 - tab["MAE_recalibration_30j"] / tab["MAE_calibration_figee"])
    return tab


def drift_summary(df: pd.DataFrame, relations: Optional[List[Relation]] = None) -> pd.DataFrame:
    """Une ligne par relation : MAE sur la période de calibration vs fin de
    série, et tendance linéaire du biais (par mois)."""
    relations = RELATIONS if relations is None else relations
    rows = []
    for rel in relations:
        md = monthly_drift(df, rel)
        follow = md[md["phase"] == "suivi"]
        x = np.arange(len(follow))
        slope_bias = np.polyfit(x, follow["biais_moyen (pred - obs)"], 1)[0] if len(follow) > 2 else np.nan
        cmp = compare_fixed_vs_rolling(df, rel)
        rows.append({
            "relation": rel.name,
            "MAE_calibration (mars-avr 2004)": md.loc[md["phase"] == "calibration", "MAE"].mean(),
            "MAE_3_derniers_mois": follow["MAE"].tail(3).mean(),
            "derive_du_biais_par_mois": slope_bias,
            "MAE_figee_suivi": cmp["MAE_calibration_figee"].mean(),
            "MAE_recalibree_suivi": cmp["MAE_recalibration_30j"].mean(),
        })
    return pd.DataFrame(rows).set_index("relation")


def drift_kalman(df: pd.DataFrame, sensor: str = "PT08.S4(NO2)", target: str = "NO2(GT)",
                 extra=("T", "RH"), fit_end: str = config.DRIFT_FIT_END) -> pd.DataFrame:
    """Dérive estimée comme un ÉTAT CACHÉ (cours ch. 2.A, « le regard de l'automaticien »).

    Modèle d'état :  NO2_ref(t) = b(t) + β·capteur(t) + γ·[T, RH](t) + ε(t)
                     b(t) = b(t−1) + η(t)        (dérive en marche aléatoire)
    La référence (GT) rend b observable. Les coefficients β, γ et les variances
    sont estimés sur la période de calibration seulement (jusqu'à ``fit_end``) ;
    on applique ensuite le FILTRE (causal) sur toute la série : b(t|t) est la
    dérive connue à l'instant t, avec son écart-type. Le filtre saute la mise
    à jour quand la référence manque : les trous sont gérés nativement.
    """
    import warnings
    import statsmodels.api as sm
    cols = [sensor, *extra]
    exog = df[cols].ffill()
    exog = exog.fillna(exog.iloc[:168].mean())
    y = df[target]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod_fit = sm.tsa.UnobservedComponents(y.loc[:fit_end], level="local level", exog=exog.loc[:fit_end])
        params = mod_fit.fit(disp=False, maxiter=300).params
        res = sm.tsa.UnobservedComponents(y, level="local level", exog=exog).filter(params)
    b = pd.Series(res.filtered_state[0], index=df.index)
    sd = pd.Series(np.sqrt(res.filtered_state_cov[0, 0, :]), index=df.index)
    b0 = b.loc[:fit_end].iloc[-24 * 14:].mean()            # niveau de référence en fin de calibration
    out = pd.DataFrame({"derive_b_t": b, "derive_relative": b - b0, "ecart_type": sd})
    out.attrs["params"] = params
    return out
