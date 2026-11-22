"""Figures de la partie 1 (style commun, palette validée daltonisme)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
FAMILY = {"ffill": "#2a78d6", "linear": "#eb6834", "pchip": "#eb6834", "profile": "#1baf7a",
          "kalman": "#6250d6", "kalman_exog": "#e87ba4"}
LABELS = {
    "ffill": "ffill (baseline)", "linear": "linéaire", "pchip": "PCHIP",
    "profile": "profil saisonnier (train)", "profile_past": "profil saisonnier passé",
    "kalman_smoother": "Kalman lisseur", "kalman_filter": "Kalman filtre",
    "kalman_exog_smoother": "Kalman + capteurs, lisseur", "kalman_exog_filter": "Kalman + capteurs, filtre",
}


def style(m: str):
    fam = "kalman_exog" if m.startswith("kalman_exog") else "kalman" if m.startswith("kalman") \
        else "profile" if m.startswith("profile") else m
    causal = m in {"ffill", "profile_past", "kalman_filter", "kalman_exog_filter"}
    dashed = causal and m != "ffill"
    if m == "pchip":                       # même famille que linéaire, trait mixte
        return dict(color=FAMILY[fam], ls="-.", lw=2, marker="^", ms=6)
    return dict(color=FAMILY[fam], ls="--" if dashed else "-", lw=2,
                marker="o" if not dashed else "s", ms=6)


def setup():
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "font.size": 10, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def save(fig, name: str):
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{name}.png")


def missing_heatmap(df: pd.DataFrame):
    """Carte des manquants : colonnes x jours (part d'heures manquantes par jour)."""
    daily = df.isna().groupby(df.index.floor("D")).mean().T
    fig, ax = plt.subplots(figsize=(11, 4.2))
    im = ax.imshow(daily.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.set_yticks(range(len(daily.index)), daily.index)
    ticks = np.arange(0, daily.shape[1], 30)
    ax.set_xticks(ticks, [daily.columns[i].strftime("%b %y") for i in ticks])
    ax.grid(False)
    for x, lab in [(config.TRAIN_END, "fin train"), (config.VAL_END, "fin val")]:
        xi = daily.columns.get_indexer([pd.Timestamp(x).floor("D")])[0]
        ax.axvline(xi, color=INK, lw=1.2, ls=":")
        ax.text(xi + 1, len(daily.index) - 0.6, lab, fontsize=8, color=INK, va="bottom",
                bbox=dict(facecolor=SURF, edgecolor="none", pad=1))
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("part d'heures manquantes dans la journée")
    ax.set_title("Carte des manquants : colonnes × jours")
    save(fig, "01_carte_manquants")
    return fig


def gap_histogram(runs: pd.DataFrame, target: str):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    L = runs["longueur_h"]
    bins = np.logspace(0, np.log10(L.max() + 1), 25)
    axes[0].hist(L, bins=bins, color=FAMILY["ffill"], edgecolor=SURF, linewidth=1.5)
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("longueur du trou (h, échelle log)"); axes[0].set_ylabel("nombre de trous")
    axes[0].set_title(f"{target} : nombre de trous")
    axes[1].hist(L, bins=bins, weights=L, color=FAMILY["linear"], edgecolor=SURF, linewidth=1.5)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("longueur du trou (h, échelle log)"); axes[1].set_ylabel("heures manquantes")
    axes[1].set_title("… pondéré par les heures perdues")
    save(fig, "02_longueurs_trous")
    return fig


def missing_by_hour(df: pd.DataFrame, target: str):
    m = df[target].isna()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    (100 * m.groupby(df.index.hour).mean()).plot.bar(ax=axes[0], color=FAMILY["ffill"], width=0.8, edgecolor=SURF)
    axes[0].set_xlabel("heure"); axes[0].set_ylabel("% manquant"); axes[0].set_title(f"{target} manquant selon l'heure")
    axes[0].tick_params(axis="x", rotation=0)
    (100 * m.groupby(df.index.to_period("M")).mean()).plot.bar(ax=axes[1], color=FAMILY["ffill"], width=0.8, edgecolor=SURF)
    axes[1].set_xlabel("mois"); axes[1].set_ylabel("% manquant"); axes[1].set_title("… selon le mois")
    axes[1].tick_params(axis="x", rotation=60)
    save(fig, "03_manquants_heure_mois")
    return fig


def mae_vs_length(summary: pd.DataFrame, methods=None, name="04_mae_par_longueur", title=None):
    methods = methods or list(LABELS)
    fig, ax = plt.subplots(figsize=(9, 5))
    for m in methods:
        g = summary[summary["methode"] == m].sort_values("longueur_h")
        if g.empty:
            continue
        st = style(m)
        ax.fill_between(g["longueur_h"], g["ic95_bas"], g["ic95_haut"], color=st["color"], alpha=0.15, lw=0)
        ax.plot(g["longueur_h"], g["mae"], label=LABELS[m], **st)
    ax.set_xscale("log")
    L = sorted(summary["longueur_h"].unique())
    ax.set_xticks(L, [str(v) for v in L]); ax.minorticks_off()
    ax.set_xlabel("longueur du trou masqué (h)"); ax.set_ylabel("MAE NO2 (µg/m³)")
    ax.set_title(title or "MAE d'imputation selon la longueur du trou (IC 95 % en bande)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9,
              title="trait plein = hors ligne / baseline\npointillé = causal", title_fontsize=8)
    save(fig, name)
    return fig


def example_gap(y: pd.Series, preds: dict, start, end, name="06_exemple_trou", title=None):
    fig, ax = plt.subplots(figsize=(11, 4))
    pad = pd.Timedelta(hours=36)
    win = slice(pd.Timestamp(start) - pad, pd.Timestamp(end) + pad)
    ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=GRID, alpha=0.6, lw=0, label="bloc masqué")
    ax.plot(y.loc[win].index, y.loc[win], color=INK, lw=1.5, label="vérité (masquée dans le bloc)")
    for m, p in preds.items():
        st = style(m); st["marker"] = None
        ax.plot(p.loc[start:end].index, p.loc[start:end], label=LABELS[m], **st)
    ax.set_ylabel("NO2 (µg/m³)")
    ax.set_title(title or "Exemple : un trou de 24 h reconstruit par chaque méthode")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    save(fig, name)
    return fig


def drift_plot(monthly: dict, name="08_derive"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    cols = [FAMILY["ffill"], FAMILY["kalman"], FAMILY["linear"], FAMILY["profile"]]  # 4 teintes distinctes
    for i, (lab, md) in enumerate(monthly.items()):
        x = pd.PeriodIndex(md.index, freq="M").to_timestamp()
        axes[0].plot(x, md["biais_moyen (pred - obs)"], color=cols[i], marker="o", lw=2, label=lab)
        axes[1].plot(x, md["MAE_relative_%"], color=cols[i], marker="o", lw=2, label=lab)
    for ax in axes:
        ax.axvspan(x.min() - pd.Timedelta(days=15), pd.Timestamp(config.DRIFT_FIT_END), color=GRID, alpha=0.6, lw=0)
        ax.axvline(pd.Timestamp(config.TRAIN_END), color=INK, ls=":", lw=1)
        ax.tick_params(axis="x", rotation=45)
    axes[0].axhline(0, color=INK2, lw=1)
    axes[0].set_ylabel("biais moyen (prédit − mesuré)")
    axes[0].set_title("Biais de la calibration figée (mars-avril 2004)")
    axes[1].set_ylabel("MAE / moyenne mesurée (%)")
    axes[1].set_title("Erreur relative mois par mois")
    axes[1].legend(loc="upper left", fontsize=9)
    axes[0].text(x.min(), axes[0].get_ylim()[1] * 0.9, " zone de calibration", fontsize=8, color=INK2)
    save(fig, name)
    return fig


def drift_slope_plot(md: pd.DataFrame, title: str, name="09_pente_mensuelle"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    x = pd.PeriodIndex(md.index, freq="M").to_timestamp()
    axes[0].errorbar(x, md["pente_du_mois"], yerr=[md["pente_du_mois"] - md["pente_ic95_bas"],
                     md["pente_ic95_haut"] - md["pente_du_mois"]], color=FAMILY["ffill"],
                     marker="o", lw=2, capsize=3)
    axes[0].axhline(md["pente_calibration_initiale"].iloc[0], color=INK2, ls="--", lw=1)
    axes[0].set_title(f"{title} : pente du mois (IC 95 %)")
    axes[0].set_ylabel("pente (µg/m³ par unité capteur)")
    axes[1].plot(x, md["moyenne_capteur"], color=FAMILY["kalman"], marker="o", lw=2)
    axes[1].set_ylabel("réponse moyenne du capteur", color=INK2)
    axes[1].set_title("Niveau moyen du capteur PT08.S4(NO2)")
    for ax in axes:
        ax.axvline(pd.Timestamp(config.TRAIN_END), color=INK, ls=":", lw=1)
        ax.tick_params(axis="x", rotation=45)
    save(fig, name)
    return fig


def drift_state_plot(dk: pd.DataFrame, name="10_derive_etat_kalman"):
    """Dérive b(t|t) estimée par filtre de Kalman : moyenne journalière ± 2 écarts-types."""
    daily = dk.resample("D").mean()
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.fill_between(daily.index, daily["derive_relative"] - 2 * daily["ecart_type"],
                    daily["derive_relative"] + 2 * daily["ecart_type"], color=FAMILY["kalman"], alpha=0.15, lw=0,
                    label="± 2 écarts-types du filtre")
    ax.plot(daily.index, daily["derive_relative"], color=FAMILY["kalman"], lw=1.6, label="dérive b(t|t), moyenne du jour")
    ax.axhline(0, color=INK2, lw=1)
    ax.axvspan(daily.index.min(), pd.Timestamp(config.DRIFT_FIT_END), color=GRID, alpha=0.6, lw=0)
    for x, lab in [(config.TRAIN_END, "fin train"), (config.VAL_END, "fin val")]:
        ax.axvline(pd.Timestamp(x), color=INK, ls=":", lw=1)
        ax.text(pd.Timestamp(x), ax.get_ylim()[1] * 0.92, " " + lab, fontsize=8, color=INK2)
    ax.set_ylabel("µg/m³ (relatif à fin avril 2004)")
    ax.set_title("Dérive PT08.S4 → NO2(GT) estimée comme état caché (filtre de Kalman, causal)")
    ax.legend(loc="upper left", fontsize=9)
    save(fig, name)
    return fig
