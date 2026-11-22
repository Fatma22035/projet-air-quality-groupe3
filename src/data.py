"""Chargement unique des données (commun aux parties 1 et 2).

Règle du binôme : on ne relit JAMAIS le CSV autrement que par ``load_raw()``.

    >>> from src.data import load_raw, clean
    >>> raw = load_raw()        # index datetime, codes -200 encore présents
    >>> df = clean(raw)         # -200 -> NaN, grille horaire, NMHC(GT) retirée
"""
from __future__ import annotations

import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from . import config
from .prep_log import log_step


def download(force: bool = False) -> "config.Path":
    """Télécharge AirQualityUCI.csv dans data/raw/ (UCI officiel, sinon miroir)."""
    dest = config.RAW_CSV
    if dest.exists() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(config.UCI_ZIP_URL, timeout=60) as r:
            with zipfile.ZipFile(io.BytesIO(r.read())) as z:
                dest.write_bytes(z.read("AirQualityUCI.csv"))
        print(f"Téléchargé depuis UCI -> {dest}")
    except Exception as exc:  # UCI parfois indisponible : miroir identique
        print(f"UCI indisponible ({exc!s:.80}) ; miroir GitHub utilisé.")
        with urllib.request.urlopen(config.MIRROR_CSV_URL, timeout=60) as r:
            dest.write_bytes(r.read())
    return dest


def load_raw(path=None, log: bool = True) -> pd.DataFrame:
    """Lit le CSV UCI brut (séparateur ';', décimale ',').

    Retourne un DataFrame indexé par ``datetime`` (Date + Time), colonnes
    numériques, codes -200 **conservés** (pour pouvoir les compter).
    """
    path = download() if path is None else path
    raw = pd.read_csv(path, sep=";", decimal=",")
    df = raw.dropna(how="all", axis=0).dropna(how="all", axis=1)  # lignes/colonnes vides du CSV
    df = df.copy()
    df.index = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H.%M.%S")
    df.index.name = "datetime"
    df = df.drop(columns=["Date", "Time"]).astype(float)
    if log:
        log_step("01_lecture_csv_lignes_vides_retirees", raw, df, "sep=';' decimal=','")
    return df


def clean(df: pd.DataFrame, drop_cols=config.DROP_COLS, log: bool = True) -> pd.DataFrame:
    """Nettoyage commun, chaque étape journalisée dans reports/prep_log.csv.

    1. code -200 -> NaN ;
    2. suppression des horodatages dupliqués (on garde la première occurrence) ;
    3. grille horaire régulière (``asfreq('h')``) : les heures absentes deviennent NaN ;
    4. abandon des colonnes trop lacunaires (NMHC(GT), ~90 % manquant).

    Aucune imputation ici : elle dépend de l'usage (hors ligne ou temps réel)
    et se fait dans ``src.imputation``.
    """
    out = df.replace(config.MISSING_CODE, np.nan)
    if log:
        log_step("02_code_-200_vers_NaN", df, out, "code manquant = -200")

    before = out
    out = out[~out.index.duplicated(keep="first")].sort_index()
    if log:
        log_step("03_doublons_horodatage_retires", before, out, "keep=first")

    before = out
    out = out.asfreq("h")
    if log:
        log_step("04_grille_horaire_reguliere", before, out, "asfreq(1h)")

    before = out
    out = out.drop(columns=[c for c in drop_cols if c in out.columns])
    if log:
        log_step("05_abandon_NMHC(GT)", before, out, "colonnes : " + ", ".join(drop_cols))
    return out


def split(df: pd.DataFrame):
    """Découpage chronologique train / val / test SANS gap (partie 1, imputation).

    train : début -> TRAIN_END
    val   : TRAIN_END + 1 h -> VAL_END
    test  : VAL_END + 1 h -> fin (jamais lu pour choisir une méthode)
    Pour la prévision (partie 2), utiliser ``split_with_gap``.
    """
    one_h = pd.Timedelta(hours=1)
    train_end = pd.Timestamp(config.TRAIN_END)
    val_end = pd.Timestamp(config.VAL_END)
    train = df.loc[:train_end]
    val = df.loc[train_end + one_h: val_end]
    test = df.loc[val_end + one_h:]
    return train, val, test


def split_with_gap(df: pd.DataFrame, gap_hours: int | None = None):
    """Découpage chronologique train / val / test pour la PRÉVISION (partie 2).

    Un gap de ``gap_hours`` heures est retiré au début de val et au début
    de test : aucun lag ni aucune cible à t+HORIZON ne peut chevaucher
    deux blocs. ``split()`` (sans gap) reste utilisé par la partie 1.
    """
    gap = pd.Timedelta(hours=config.GAP_HOURS if gap_hours is None else gap_hours)
    one_h = pd.Timedelta(hours=1)
    train_end = pd.Timestamp(config.TRAIN_END)
    val_end = pd.Timestamp(config.VAL_END)
    train = df.loc[:train_end]
    val = df.loc[train_end + gap + one_h: val_end]
    test = df.loc[val_end + gap + one_h:]
    return train, val, test