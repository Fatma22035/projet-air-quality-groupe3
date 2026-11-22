"""Partie 1 (Ahmedou) : diagnostic des manquants et imputation.

Contenu
-------
* Diagnostic : ``missing_table``, ``gap_runs``, ``gap_length_table``,
  ``missingness_mechanism``, ``cooccurrence_table``.
* Méthodes d'imputation (une série ``pd.Series`` horaire avec NaN en entrée) :

  ===================  =====================================  ================
  nom                  principe                               utilise le futur ?
  ===================  =====================================  ================
  ffill                dernière valeur connue (BASELINE)      non
  linear               interpolation linéaire entre bornes    OUI
  pchip                cubique monotone (Fritsch-Carlson)     OUI
  profile              moyenne heure x jour, toute la période OUI (dans le train)
  profile_past         moyenne heure x jour des 6 dernières   non
                       semaines, strictement passées
  kalman_smoother      modèle à composantes inobservées,      OUI
                       lisseur de Rauch-Tung-Striebel
  kalman_filter        même modèle, filtre (prédiction        non
                       à partir du passé seulement)
  kalman_exog_*        idem + capteurs PT08.* / T / RH        selon variante
  ===================  =====================================  ================

* Mécanisme : ``little_mcar_test`` (MCAR), ``missingness_auc`` (MAR),
  ``mnar_sensitivity`` (MNAR, analyse de sensibilité δ), ``quality_table``.
* Protocole : ``sample_blocks`` (masquage de blocs connus), ``run_benchmark``,
  ``bootstrap_summary`` (moyenne ± écart-type, IC à 95 %), ``dm_table``
  (Diebold-Mariano vs ffill), ``friedman_nemenyi`` ; ``causality_check`` (tâche 3).
* ``impute_online(df, method, cols, limit, indicator)`` : la fonction causale
  fournie à la partie 2, avec indicateur de manque et limite de trou.

Tout est aligné sur le cours AML313 (ch. 2.A imputation et dérive, ch. 5.A
comparaison statistique) ; outils : pandas, numpy, scipy, statsmodels, scikit-learn.

Règles anti-fuite respectées : paramètres de Kalman et profils estimés sur le
train seulement, aucune fenêtre centrée, la période de test n'est jamais lue.
"""
from __future__ import annotations

import warnings
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from . import config

# --------------------------------------------------------------------------
# 1. Diagnostic
# --------------------------------------------------------------------------

def missing_table(raw: pd.DataFrame, code: float = config.MISSING_CODE) -> pd.DataFrame:
    """Nombre de codes -200 et % manquant par colonne (sur le DataFrame brut)."""
    n = len(raw)
    tab = pd.DataFrame({
        "n_code_-200": (raw == code).sum(),
        "n_autres_NaN": raw.isna().sum(),
    })
    tab["n_manquants"] = tab["n_code_-200"] + tab["n_autres_NaN"]
    tab["pct_manquant"] = (100 * tab["n_manquants"] / n).round(2)
    return tab.sort_values("pct_manquant", ascending=False)


def gap_runs(s: pd.Series) -> pd.DataFrame:
    """Liste des trous (suites de NaN consécutifs) : début, fin, longueur en heures."""
    isna = s.isna().to_numpy()
    if not isna.any():
        return pd.DataFrame(columns=["debut", "fin", "longueur_h"])
    edges = np.diff(np.concatenate([[0], isna.astype(int), [0]]))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1
    return pd.DataFrame({
        "debut": s.index[starts],
        "fin": s.index[ends],
        "longueur_h": ends - starts + 1,
    })


def gap_length_table(s: pd.Series, bins=config.GAP_BINS, labels=config.GAP_BIN_LABELS) -> pd.DataFrame:
    """Distribution des longueurs de trous : nombre de trous ET heures couvertes."""
    runs = gap_runs(s)
    cls = pd.cut(runs["longueur_h"], bins=bins, labels=labels, right=True)
    tab = runs.groupby(cls, observed=False)["longueur_h"].agg(n_trous="count", heures="sum")
    tab["pct_trous"] = (100 * tab["n_trous"] / tab["n_trous"].sum()).round(1)
    tab["pct_heures_manquantes"] = (100 * tab["heures"] / tab["heures"].sum()).round(1)
    tab.index.name = "longueur"
    return tab


def missingness_mechanism(df: pd.DataFrame, target: str = config.TARGET,
                          covariates: Optional[List[str]] = None) -> pd.DataFrame:
    """Compare les covariables quand ``target`` est présent vs manquant.

    Pour chaque covariable : médiane (présent / manquant), différence
    standardisée (SMD) et p-valeur de Mann-Whitney. Une différence nette
    contredit MCAR (le fait de manquer dépend d'une variable observée).
    """
    if covariates is None:
        covariates = ["heure", "jour_semaine", "mois", "T", "RH", "AH",
                      "PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)",
                      "PT08.S4(NO2)", "PT08.S5(O3)"]
    d = df.copy()
    d["heure"] = d.index.hour
    d["jour_semaine"] = d.index.dayofweek
    d["mois"] = d.index.month
    miss = d[target].isna()
    rows = []
    for c in covariates:
        a, b = d.loc[~miss, c].dropna(), d.loc[miss, c].dropna()
        if len(a) < 5 or len(b) < 5:
            continue
        smd = (b.mean() - a.mean()) / np.sqrt((a.var() + b.var()) / 2)
        p = stats.mannwhitneyu(a, b).pvalue
        rows.append({"variable": c, "mediane_si_present": a.median(),
                     "mediane_si_manquant": b.median(), "SMD": round(smd, 3),
                     "p_MannWhitney": p, "n_manquant_avec_info": len(b)})
    return pd.DataFrame(rows).set_index("variable")


def missingness_auc(df: pd.DataFrame, target: str = config.TARGET, seed: int = config.SEED) -> pd.Series:
    """AUC d'une régression logistique qui prédit « target manquant » à partir
    de variables observées (validation croisée temporelle par blocs).

    AUC ~ 0.5 : compatible MCAR. AUC >> 0.5 : le manque est prévisible à partir
    de l'observé (au moins MAR).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.compose import make_column_transformer

    d = df.copy()
    d["heure"] = d.index.hour
    d["jour_semaine"] = d.index.dayofweek
    y = d[target].isna().astype(int)
    sets = {
        "heure + jour": (["heure", "jour_semaine"], []),
        "météo (T, RH, AH)": ([], ["T", "RH", "AH"]),
        "capteurs PT08.*": ([], ["PT08.S1(CO)", "PT08.S3(NOx)", "PT08.S4(NO2)", "PT08.S5(O3)"]),
        "tout": (["heure", "jour_semaine"], ["T", "RH", "AH", "PT08.S1(CO)", "PT08.S3(NOx)",
                                              "PT08.S4(NO2)", "PT08.S5(O3)"]),
    }
    out = {}
    for name, (cat, num) in sets.items():
        X = d[cat + num]
        ok = X.notna().all(axis=1)
        X, yy = X[ok], y[ok]
        ct = make_column_transformer(
            *( [(OneHotEncoder(handle_unknown="ignore"), cat)] if cat else [] ),
            *( [(StandardScaler(), num)] if num else [] ))
        model = make_pipeline(ct, LogisticRegression(max_iter=2000, random_state=seed))
        aucs = []
        for tr, te in TimeSeriesSplit(n_splits=5).split(X):
            if yy.iloc[te].nunique() < 2 or yy.iloc[tr].nunique() < 2:
                continue
            model.fit(X.iloc[tr], yy.iloc[tr])
            aucs.append(roc_auc_score(yy.iloc[te], model.predict_proba(X.iloc[te])[:, 1]))
        out[name] = float(np.mean(aucs))
    return pd.Series(out, name="AUC_moyenne_CV").round(3)


def cooccurrence_table(df: pd.DataFrame, target: str = config.TARGET) -> pd.DataFrame:
    """Quand ``target`` manque, quelle part des autres colonnes manque aussi ?"""
    miss = df[target].isna()
    tab = pd.DataFrame({
        "P(col manquante | cible manquante) %": (100 * df[miss].isna().mean()).round(1),
        "P(col manquante | cible présente) %": (100 * df[~miss].isna().mean()).round(1),
    })
    return tab.drop(index=target)


# Plages physiquement plausibles (validité, cours ch. 2.A « Qualité des données »)
PHYSICAL_RANGES = {"CO(GT)": (0, 50), "C6H6(GT)": (0, 100), "NOx(GT)": (0, 2000),
                   "NO2(GT)": (0, 1000), "T": (-20, 50), "RH": (0, 100), "AH": (0, 5)}


def quality_table(raw: pd.DataFrame, clean_df: pd.DataFrame) -> pd.DataFrame:
    """Quatre dimensions de qualité du cours : unicité, validité, cohérence, complétude."""
    rows = []
    n_dup_ts = int(raw.index.duplicated().sum())
    n_dup_rows = int(raw.reset_index().duplicated().sum())
    rows.append(("Unicité", "horodatages dupliqués / lignes dupliquées", f"{n_dup_ts} / {n_dup_rows}"))
    bad = {c: int(((clean_df[c] < lo) | (clean_df[c] > hi)).sum())
           for c, (lo, hi) in PHYSICAL_RANGES.items() if c in clean_df}
    rows.append(("Validité", "valeurs hors plage physique (hors -200)",
                 ", ".join(f"{c}: {v}" for c, v in bad.items())))
    steps = clean_df.index.to_series().diff().dropna().value_counts()
    rows.append(("Cohérence", "pas de temps observés", ", ".join(f"{k}: {v}" for k, v in steps.items())))
    full = pd.date_range(raw.index.min(), raw.index.max(), freq="h")
    rows.append(("Complétude", "part de la grille horaire présente / part de cellules mesurées",
                 f"{100 * raw.index.nunique() / len(full):.1f} % / "
                 f"{100 * clean_df.notna().to_numpy().mean():.1f} %"))
    return pd.DataFrame(rows, columns=["dimension", "indicateur", "valeur"]).set_index("dimension")


def little_mcar_test(df: pd.DataFrame, cols: List[str], max_iter: int = 200, tol: float = 1e-6) -> dict:
    """Test MCAR de Little (1988), cité dans le cours (ch. 2.A).

    Moyenne et covariance estimées par EM sous hypothèse gaussienne, puis
    d² = Σ_j n_j (ȳ_j − μ_j)ᵀ Σ_j⁻¹ (ȳ_j − μ_j) sur les motifs de manque j,
    comparé à un χ² à Σ p_j − p degrés de liberté. H0 : MCAR.
    """
    X = df[cols].to_numpy(dtype=float)
    X = X[~np.isnan(X).all(axis=1)]
    n, p = X.shape
    M = np.isnan(X)
    mu = np.nanmean(X, axis=0)
    S = np.diag(np.nanvar(X, axis=0))
    patterns, inv = np.unique(M, axis=0, return_inverse=True)
    inv = inv.ravel()
    for _ in range(max_iter):
        T1, T2 = np.zeros(p), np.zeros((p, p))
        for j, pat in enumerate(patterns):
            rows = X[inv == j]
            o, m = ~pat, pat
            Xi = rows.copy()
            C = np.zeros((p, p))
            if m.any():
                Soo_inv = np.linalg.pinv(S[np.ix_(o, o)])
                B = S[np.ix_(m, o)] @ Soo_inv
                Xi[:, m] = mu[m] + (rows[:, o] - mu[o]) @ B.T
                C[np.ix_(m, m)] = S[np.ix_(m, m)] - B @ S[np.ix_(o, m)]
            T1 += Xi.sum(axis=0)
            T2 += Xi.T @ Xi + len(rows) * C
        mu_new = T1 / n
        S_new = T2 / n - np.outer(mu_new, mu_new)
        done = np.max(np.abs(mu_new - mu)) < tol and np.max(np.abs(S_new - S)) < tol
        mu, S = mu_new, S_new
        if done:
            break
    d2, dof = 0.0, 0
    for j, pat in enumerate(patterns):
        o = ~pat
        if not o.any():
            continue
        rows = X[inv == j][:, o]
        diff = rows.mean(axis=0) - mu[o]
        d2 += len(rows) * diff @ np.linalg.pinv(S[np.ix_(o, o)]) @ diff
        dof += int(o.sum())
    dof -= p
    return {"variables": cols, "n": n, "n_motifs": len(patterns), "d2": float(d2),
            "ddl": dof, "p_value": float(stats.chi2.sf(d2, dof))}


# --------------------------------------------------------------------------
# 2. Méthodes d'imputation
# --------------------------------------------------------------------------

def _fill(s: pd.Series, est) -> pd.Series:
    """Ne remplace que les NaN de ``s``. Si la série observée est positive
    (concentrations, réponses de capteurs), l'estimation est bornée à >= 0 ;
    la température, elle, peut être négative et n'est pas bornée."""
    est = pd.Series(np.asarray(est, dtype=float), index=s.index)
    if s.notna().any() and np.nanmin(s.to_numpy()) >= 0:
        est = est.clip(lower=0)
    return s.where(s.notna(), est)


def impute_ffill(s: pd.Series, **_) -> pd.Series:
    """Baseline : dernière valeur connue. Causale."""
    return s.ffill()


def impute_linear(s: pd.Series, **_) -> pd.Series:
    """Interpolation linéaire entre la dernière valeur avant et la première
    après le trou. Utilise le futur : non disponible en temps réel."""
    return s.interpolate(method="time", limit_area="inside")


def impute_pchip(s: pd.Series, **_) -> pd.Series:
    """Interpolation cubique monotone PCHIP (Fritsch & Carlson, 1980 ; cours
    ch. 2.A) : sans dépassement sur un front, contrairement à la spline.
    Hors ligne (utilise le futur)."""
    return _fill(s, s.interpolate(method="pchip", limit_area="inside"))


def _keys(idx: pd.DatetimeIndex):
    return idx.dayofweek * 24 + idx.hour, idx.hour


def impute_profile(s: pd.Series, ref: Optional[pd.Series] = None, **_) -> pd.Series:
    """Profil saisonnier figé : moyenne par (jour de semaine x heure) calculée
    sur ``ref`` (par défaut la série elle-même, valeurs masquées exclues).

    Dans le benchmark, ``ref`` = train masqué : la moyenne utilise des heures
    postérieures au trou -> méthode hors ligne. Appliqué à une période
    postérieure au train, le même profil devient causal.
    """
    ref = s if ref is None else ref
    k, h = _keys(ref.index)
    prof_dh = ref.groupby(k).mean()
    prof_h = ref.groupby(h).mean()
    ks, hs = _keys(s.index)
    est = pd.Series(prof_dh.reindex(ks).to_numpy(), index=s.index)
    est = est.fillna(pd.Series(prof_h.reindex(hs).to_numpy(), index=s.index))
    return _fill(s, est.fillna(ref.mean()))


def impute_profile_past(s: pd.Series, weeks: int = 6, **_) -> pd.Series:
    """Profil saisonnier causal : à l'instant t, moyenne des valeurs observées
    au même (jour x heure) pendant les ``weeks`` dernières semaines,
    STRICTEMENT avant t. Repli : même heure sur les 14 derniers jours, puis
    dernière valeur connue."""
    k, h = _keys(s.index)
    by_dh = s.groupby(k).transform(lambda x: x.shift(1).rolling(weeks, min_periods=1).mean())
    by_h = s.groupby(h).transform(lambda x: x.shift(1).rolling(14, min_periods=1).mean())
    est = by_dh.fillna(by_h).fillna(s.ffill())
    return _fill(s, est)


# ---- Kalman (statsmodels, modèle à composantes inobservées) ---------------

KALMAN_SPEC = dict(
    level="local level",
    freq_seasonal=[{"period": 24, "harmonics": 4}, {"period": 168, "harmonics": 2}],
    stochastic_freq_seasonal=[True, False],
    autoregressive=1,
)
EXOG_COLS = ["PT08.S1(CO)", "PT08.S3(NOx)", "PT08.S4(NO2)", "T", "RH"]


def _uc(y: pd.Series, exog: Optional[pd.DataFrame] = None):
    import statsmodels.api as sm
    return sm.tsa.UnobservedComponents(y, exog=exog, **KALMAN_SPEC)


def _prep_exog(exog: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Exogènes sans NaN, de façon causale : ffill (le modèle exige des
    exogènes complètes). Seuls d'éventuels NaN en tout début de série (sans
    passé) reçoivent la moyenne de la première semaine."""
    if exog is None:
        return None
    e = exog.ffill()
    return e.fillna(exog.iloc[:168].mean())


def fit_kalman(y_train: pd.Series, exog_train: Optional[pd.DataFrame] = None) -> pd.Series:
    """Estime les variances du modèle par maximum de vraisemblance
    (le filtre de Kalman gère nativement les NaN). À appeler sur le TRAIN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _uc(y_train, _prep_exog(exog_train)).fit(disp=False, maxiter=300)
    return res.params


def kalman_run(s: pd.Series, params: pd.Series, exog: Optional[pd.DataFrame] = None):
    """Applique le modèle à paramètres FIXES ; renvoie (filtre, lisseur).

    * filtre : prédiction à un pas, n'utilise que y[0..t-1] (causal) ; dans un
      trou, la prédiction se propage d'heure en heure sans observation ;
    * lisseur : utilise toute la série, donc le futur (hors ligne).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _uc(s, _prep_exog(exog)).smooth(params)
    filt = res.filter_results.forecasts[0]
    smooth = res.smoother_results.smoothed_forecasts[0]
    return _fill(s, filt), _fill(s, smooth)


# --------------------------------------------------------------------------
# 3. Masquage de blocs connus, benchmark et comparaison statistique
# --------------------------------------------------------------------------

OFFLINE = {"linear": "ffill", "pchip": "ffill", "profile": "profile_past",
           "kalman_smoother": "kalman_filter",
           "kalman_exog_smoother": "kalman_exog_filter"}  # version hors ligne -> pendant causal
CAUSAL = {"ffill", "profile_past", "kalman_filter", "kalman_exog_filter"}
METHOD_ORDER = ["ffill", "linear", "pchip", "profile", "profile_past", "kalman_smoother",
                "kalman_filter", "kalman_exog_smoother", "kalman_exog_filter"]


def sample_blocks(s: pd.Series, length: int, n_blocks: int, rng: np.random.Generator,
                  min_obs_frac: float = config.MIN_OBS_FRAC, spacing: int = 24,
                  min_start: int = 24 * 7) -> List[int]:
    """Tire ``n_blocks`` positions de départ de blocs de ``length`` heures :

    * au moins ``min_obs_frac`` des heures du bloc sont observées (les trous
      d'origine, surtout l'heure de calibration de 3 h, ne sont pas notés) ;
    * l'heure juste avant et juste après le bloc sont observées (sinon ffill /
      linéaire n'auraient pas d'ancre et la comparaison serait injuste) ;
    * blocs disjoints et séparés d'au moins ``spacing`` heures ;
    * départ après ``min_start`` heures (historique minimal pour les profils).
    """
    obs = s.notna().to_numpy().astype(int)
    n = len(obs)
    cs = np.concatenate([[0], np.cumsum(obs)])
    starts = np.arange(max(1, min_start), n - length - 1)
    frac = (cs[starts + length] - cs[starts]) / length
    ok = (frac >= min_obs_frac) & (obs[starts - 1] == 1) & (obs[starts + length] == 1)
    cand = starts[ok]
    rng.shuffle(cand)
    chosen, taken = [], np.zeros(n, dtype=bool)
    for st in cand:
        lo, hi = max(0, st - spacing), min(n, st + length + spacing)
        if not taken[lo:hi].any():
            chosen.append(int(st))
            taken[st:st + length] = True
            if len(chosen) == n_blocks:
                break
    return sorted(chosen)


def n_blocks_for(length: int) -> int:
    return int(max(3, min(50, config.MASKED_HOURS_PER_REP // length)))


def run_benchmark(y: pd.Series, exog: Optional[pd.DataFrame] = None,
                  lengths: Iterable[int] = config.GAP_LENGTHS,
                  n_reps: int = config.N_REPEATS, seed: int = config.SEED,
                  params: Optional[pd.Series] = None, params_exog: Optional[pd.Series] = None,
                  eval_start: Optional[str] = None, verbose: bool = True):
    """Masque des blocs connus de ``y`` (TRAIN uniquement) et mesure la MAE de
    chaque méthode sur les seules valeurs masquées (protocole du cours, ch. 2.A).

    Retourne ``(bench, errors)`` :
    * ``bench`` : tableau long longueur, repetition, methode, mae, n_points ;
    * ``errors[(L, methode)]`` : erreurs absolues point par point, dans le même
      ordre pour toutes les méthodes (appariées) -> test de Diebold-Mariano.

    ``eval_start`` : ne masquer que des blocs commençant après cette date
    (contrôle de robustesse sur la validation, paramètres venant du train).
    """
    min_start = 24 * 7
    if eval_start is not None:
        min_start = max(min_start, int(y.index.searchsorted(pd.Timestamp(eval_start))))
    if params is None:
        params = fit_kalman(y)
    if exog is not None and params_exog is None:
        params_exog = fit_kalman(y, exog)
    rows, errors = [], {}
    for L in lengths:
        nb = n_blocks_for(L)
        for r in range(n_reps):
            rng = np.random.default_rng([seed, L, r])
            starts = sample_blocks(y, L, nb, rng, min_start=min_start)
            mask = np.zeros(len(y), dtype=bool)
            for st in starts:
                mask[st:st + L] = True
            mask &= y.notna().to_numpy()          # on ne note que des valeurs réellement connues
            ym = y.copy()
            ym[mask] = np.nan
            preds: Dict[str, pd.Series] = {
                "ffill": impute_ffill(ym),
                "linear": impute_linear(ym),
                "pchip": impute_pchip(ym),
                "profile": impute_profile(ym),
                "profile_past": impute_profile_past(ym),
            }
            preds["kalman_filter"], preds["kalman_smoother"] = kalman_run(ym, params)
            if exog is not None:
                preds["kalman_exog_filter"], preds["kalman_exog_smoother"] = kalman_run(ym, params_exog, exog)
            truth = y.to_numpy()[mask]
            for m, p in preds.items():
                err = np.abs(p.to_numpy()[mask] - truth)
                errors.setdefault((L, m), []).append(err)
                rows.append({"longueur_h": L, "repetition": r, "methode": m,
                             "mae": float(np.nanmean(err)), "n_points": int(mask.sum()),
                             "n_blocs": len(starts), "n_non_imputes": int(np.isnan(err).sum())})
        if verbose:
            print(f"  longueur {L:>4} h : {n_reps} répétitions x {nb} blocs")
    errors = {k: np.concatenate(v) for k, v in errors.items()}
    return pd.DataFrame(rows), errors


def bootstrap_summary(bench: pd.DataFrame, n_boot: int = config.N_BOOT,
                      seed: int = config.SEED, baseline: str = "ffill") -> pd.DataFrame:
    """Par (longueur, méthode) : MAE moyenne ± écart-type sur les répétitions
    (variance, cours ch. 5.A), IC à 95 % par bootstrap percentile sur les
    répétitions de masquage (demandé dans le plan du binôme), et gain relatif
    vs la baseline avec IC (bootstrap apparié : mêmes répétitions)."""
    rng = np.random.default_rng(seed)
    out = []
    wide = bench.pivot_table(index=["longueur_h", "repetition"], columns="methode", values="mae")
    for L, g in wide.groupby(level=0):
        R = len(g)
        idx = rng.integers(0, R, size=(n_boot, R))
        base = g[baseline].to_numpy()
        for m in g.columns:
            v = g[m].to_numpy()
            bm = v[idx].mean(axis=1)
            gain = 100 * (1 - v[idx].mean(axis=1) / base[idx].mean(axis=1))
            out.append({"longueur_h": L, "methode": m, "mae": v.mean(), "ecart_type": v.std(ddof=1),
                        "ic95_bas": np.percentile(bm, 2.5), "ic95_haut": np.percentile(bm, 97.5),
                        "gain_vs_ffill_%": 100 * (1 - v.mean() / base.mean()),
                        "gain_ic95_bas": np.percentile(gain, 2.5),
                        "gain_ic95_haut": np.percentile(gain, 97.5),
                        "causale": m in CAUSAL})
    return pd.DataFrame(out)


def mae_table(summary: pd.DataFrame, with_ci: bool = True, fmt: str = "ic") -> pd.DataFrame:
    """Tableau lisible méthode x longueur.
    fmt="ic" : « MAE [IC bas ; IC haut] » ; fmt="sd" : « MAE ± écart-type »."""
    if not with_ci:
        tab = summary.pivot(index="methode", columns="longueur_h", values="mae").round(1)
    else:
        f = (lambda r: f"{r.mae:.1f} [{r.ic95_bas:.1f} ; {r.ic95_haut:.1f}]") if fmt == "ic" \
            else (lambda r: f"{r.mae:.1f} ± {r.ecart_type:.1f}")
        tab = summary.assign(cell=lambda d: d.apply(f, axis=1)).pivot(
            index="methode", columns="longueur_h", values="cell")
    return tab.reindex([m for m in METHOD_ORDER if m in tab.index])


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, lag: int = 1) -> tuple:
    """Test de Diebold & Mariano (1995) sur erreurs absolues appariées (cours ch. 5.A).

    d_t = |e1_t| - |e2_t| ; variance de long terme de Newey-West (noyau de
    Bartlett, ``lag`` retards) car les erreurs d'un même trou sont corrélées.
    Statistique ~ N(0, 1) sous H0 « même précision ». Négative : e1 meilleure.
    """
    d = np.abs(e1) - np.abs(e2)
    d = d[~np.isnan(d)]
    n = len(d)
    dc = d - d.mean()
    lr = dc @ dc / n
    for k in range(1, min(lag, n - 1) + 1):
        lr += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n
    stat = d.mean() / np.sqrt(lr / n)
    return float(stat), float(2 * stats.norm.sf(abs(stat)))


def dm_table(errors: dict, baseline: str = "ffill") -> pd.DataFrame:
    """Diebold-Mariano de chaque méthode contre la baseline, par longueur."""
    rows = []
    for (L, m), e in errors.items():
        if m == baseline:
            continue
        stat, p = diebold_mariano(e, errors[(L, baseline)], lag=min(L, 168))
        rows.append({"longueur_h": L, "methode": m, "DM": round(stat, 2), "p_value": p,
                     "verdict": ("meilleure que ffill" if stat < 0 else "moins bonne que ffill")
                     if p < 0.05 else "pas de différence significative"})
    return pd.DataFrame(rows)


# Valeurs critiques q_0.05 du test de Nemenyi (Demšar, 2006, tableau 5)
_NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
                8: 3.031, 9: 3.102, 10: 3.164}


def friedman_nemenyi(bench: pd.DataFrame) -> pd.DataFrame:
    """Plus de deux méthodes : test de Friedman sur les rangs (répétitions =
    blocs) puis distance critique de Nemenyi (Demšar, 2006 ; cours ch. 5.A).
    Deux méthodes dont les rangs moyens diffèrent de moins de CD ne sont pas
    significativement différentes."""
    rows = []
    for L, g in bench.groupby("longueur_h"):
        w = g.pivot(index="repetition", columns="methode", values="mae")
        w = w[[m for m in METHOD_ORDER if m in w.columns]]
        n, k = w.shape
        chi2, p = stats.friedmanchisquare(*[w[c] for c in w.columns])
        ranks = w.rank(axis=1).mean()
        cd = _NEMENYI_Q05[k] * np.sqrt(k * (k + 1) / (6 * n))
        best = ranks.idxmin()
        row = {"longueur_h": L, "Friedman_chi2": round(chi2, 1), "p_value": p, "CD_Nemenyi": round(cd, 2),
               "meilleur_rang": best,
               "a_egalite_avec_le_meilleur": ", ".join(m for m in ranks.index
                                                      if m != best and ranks[m] - ranks[best] < cd)}
        row.update({f"rang_{m}": round(r, 2) for m, r in ranks.items()})
        rows.append(row)
    return pd.DataFrame(rows).set_index("longueur_h")


def recommendation(summary: pd.DataFrame, causal_only: bool = False,
                   methods: Optional[List[str]] = None) -> pd.DataFrame:
    """Meilleure méthode par longueur ; si son IC chevauche celui d'une méthode
    plus simple, on recommande la plus simple (principe de parcimonie).
    ``methods`` restreint la comparaison (ex. les 4 méthodes du sujet)."""
    rows = []
    for L, g in summary.groupby("longueur_h"):
        if causal_only:
            g = g[g["causale"]]
        if methods is not None:
            g = g[g["methode"].isin(methods)]
        best = g.loc[g["mae"].idxmin()]
        g = g.assign(rank=g["methode"].map(METHOD_ORDER.index))
        tied = g[g["ic95_bas"] <= best["ic95_haut"]].sort_values("rank")
        pick = tied.iloc[0]
        rows.append({"longueur_h": L, "meilleure_MAE": best["methode"],
                     "MAE_min": round(best["mae"], 1),
                     "recommandee (parcimonie)": pick["methode"],
                     "MAE_recommandee": round(pick["mae"], 1)})
    return pd.DataFrame(rows).set_index("longueur_h")



# --------------------------------------------------------------------------
# 4. Tâche 3 : hors ligne vs temps réel
# --------------------------------------------------------------------------

def causality_check(methods: Dict[str, Callable[[pd.Series], pd.Series]], s: pd.Series,
                    times: Iterable[pd.Timestamp]) -> pd.DataFrame:
    """Pour chaque instant t (NaN dans ``s``), compare :

    * la valeur imputée « en temps réel », calculée avec s[: t] seulement ;
    * la valeur imputée « hors ligne », calculée avec toute la série.

    Une méthode est utilisable en temps réel ssi les deux coïncident
    (et existent). Linéaire : NaN en temps réel (pas de borne droite) ;
    lisseur de Kalman : valeur révisée quand le futur arrive.
    """
    rows = []
    for name, f in methods.items():
        full = f(s)
        diffs, n_nan = [], 0
        for t in times:
            rt = f(s.loc[:t]).loc[t]
            if np.isnan(rt):
                n_nan += 1
            else:
                diffs.append(abs(rt - full.loc[t]))
        rows.append({"methode": name, "n_instants": len(list(times)),
                     "n_non_calculable_en_temps_reel": n_nan,
                     "ecart_moyen_tempsreel_vs_horsligne": float(np.mean(diffs)) if diffs else np.nan,
                     "ecart_max": float(np.max(diffs)) if diffs else np.nan})
    out = pd.DataFrame(rows).set_index("methode")
    out["utilisable_temps_reel"] = (out["n_non_calculable_en_temps_reel"] == 0) & \
                                   (out["ecart_max"].fillna(np.inf) < 1e-6)
    return out


# --------------------------------------------------------------------------
# 5. Point de jonction avec la partie 2
# --------------------------------------------------------------------------

_PARAMS_CACHE: Dict[tuple, pd.Series] = {}


def _hours_into_gap(s: pd.Series) -> np.ndarray:
    """Pour chaque NaN, son rang dans le trou en cours (1, 2, …) : grandeur
    CAUSALE (à l'instant t on sait depuis combien d'heures la mesure manque,
    pas combien de temps elle manquera encore)."""
    isna = s.isna().to_numpy()
    out = np.zeros(len(s), dtype=int)
    run = 0
    for i, v in enumerate(isna):
        run = run + 1 if v else 0
        out[i] = run
    return out


def impute_online(df: pd.DataFrame, method: str = "ffill", cols: Optional[List[str]] = None,
                  fit_end: str = config.TRAIN_END, limit: Optional[int] = None,
                  indicator: bool = False) -> pd.DataFrame:
    """Remplit les NaN en n'utilisant QUE le passé de chaque instant t.

    method   : "ffill" | "kalman_filter" | "profile_past"
               | "kalman_exog_filter" (Kalman multivarié : capteurs PT08.*/T/RH
                 en exogènes ; recommandé pour NO2(GT), ~30 s d'ajustement)
    cols     : colonnes à imputer (défaut : toutes les colonnes numériques)
    fit_end  : fin de la période où les paramètres de Kalman sont estimés
               (TRAIN_END par défaut : jamais de paramètre appris sur val/test).
    limit    : n'impute que les ``limit`` premières heures de chaque trou ; la
               suite reste NaN (cours : « exclure les trous longs, imputer
               seulement les trous courts » pour l'apprentissage). Causal.
    indicator: ajoute une colonne binaire ``<col>_manquant`` par colonne imputée
               (cours : « ffill (ou Kalman) + indicateur de manque » en ligne).

    Retourne un DataFrame de même index, sans valeur future utilisée.
    Garanties (vérifiées par tests/test_imputation.py) :
      impute_online(df)[: t] == impute_online(df[: t]) pour tout t >= fit_end
      (pour ffill et profile_past : pour tout t) ;
      les valeurs observées ne sont jamais modifiées.
    Les NaN en tout début de série (aucun passé) restent NaN.
    """
    if method not in {"ffill", "kalman_filter", "profile_past", "kalman_exog_filter"}:
        raise ValueError(f"méthode inconnue ou non causale : {method!r}")
    out = df.copy()
    cols = list(df.select_dtypes("number").columns) if cols is None else cols
    for c in cols:
        s = df[c]
        if indicator:
            out[f"{c}_manquant"] = s.isna().astype(int)
        if not s.isna().any():
            continue
        if method == "ffill":
            filled = impute_ffill(s)
        elif method == "profile_past":
            filled = impute_profile_past(s)
        else:
            exog = None
            if method == "kalman_exog_filter":
                exog = df[[e for e in EXOG_COLS if e != c and e in df.columns]]
            train = s.loc[:fit_end]
            key = (method, c, str(fit_end), int(train.notna().sum()), float(np.nansum(train.to_numpy())))
            if key not in _PARAMS_CACHE:
                _PARAMS_CACHE[key] = fit_kalman(train, None if exog is None else exog.loc[:fit_end])
            filled, _ = kalman_run(s, _PARAMS_CACHE[key], exog)
            first = s.first_valid_index()
            filled[: first] = s[: first]          # pas de passé -> on laisse NaN
        if limit is not None:
            filled = filled.where(_hours_into_gap(s) <= limit)
        out[c] = filled
    return out


def imputed_share(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Proportion imputée par variable (à donner dans tout rapport, cours ch. 2.A)."""
    cols = [c for c in before.columns if c in after.columns and not c.endswith("_manquant")]
    n = len(before)
    imp = (before[cols].isna() & after[cols].notna()).sum()
    left = after[cols].isna().sum()
    return pd.DataFrame({"% imputé": (100 * imp / n).round(2),
                         "% encore manquant": (100 * left / n).round(2)})


# --------------------------------------------------------------------------
# 6. MNAR : analyse de sensibilité (le mécanisme MNAR n'est pas testable)
# --------------------------------------------------------------------------

def mnar_sensitivity(y: pd.Series, imputed: pd.Series, deltas=(-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3),
                     threshold: Optional[float] = None) -> pd.DataFrame:
    """Cours ch. 2.A : « décaler les valeurs imputées de δ et vérifier la
    stabilité de la conclusion ». Les valeurs imputées sont multipliées par
    (1 + δ) (scénario MNAR : les vraies valeurs manquantes étaient plus
    hautes ou plus basses que ce que prédit le modèle MAR).

    Conclusions suivies : moyenne mensuelle de NO2 et classement des mois,
    et (optionnel) part d'heures au-dessus de ``threshold``.
    """
    miss = y.isna() & imputed.notna()
    month = y.index.to_period("M")
    rows = []
    ref_rank = None
    for d in deltas:
        z = imputed.copy()
        z[miss] = imputed[miss] * (1 + d)
        mm = z.groupby(month).mean()
        rank = mm.rank(ascending=False)
        if d == 0:
            ref_rank = rank
        row = {"delta_%": int(round(100 * d)), "moyenne_globale": z.mean(),
               "mois_le_plus_pollue": str(mm.idxmax()), "mois_le_moins_pollue": str(mm.idxmin()),
               "ecart_max_moyenne_mensuelle": float((mm - imputed.groupby(month).mean()).abs().max())}
        if threshold is not None:
            row[f"% heures > {threshold:g}"] = float(100 * (z > threshold).mean())
        rows.append((row, rank))
    out = []
    for row, rank in rows:
        row["mois_dont_le_rang_change"] = int((rank != ref_rank).sum())
        out.append(row)
    return pd.DataFrame(out).set_index("delta_%")
