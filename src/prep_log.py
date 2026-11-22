"""Journal de préparation partagé : reports/prep_log.csv.

Chaque transformation ajoute (ou met à jour) une ligne
``etape, lignes_avant, lignes_apres, nan_avant, nan_apres, parametre``
(colonnes Étape / Avant / Après / Paramètre du journal du cours, ch. 2.A).
L'écriture est idempotente : relancer le pipeline remplace la ligne de même
``etape`` au lieu de la dupliquer, ce qui garde le journal lisible après
plusieurs ``make all``.
"""
from __future__ import annotations

import pandas as pd

from . import config

# Les 5 colonnes décidées en binôme + « parametre » (colonne du journal du cours, ch. 2.A)
COLUMNS = ["etape", "lignes_avant", "lignes_apres", "nan_avant", "nan_apres", "parametre"]


def _nan(df) -> int:
    return int(pd.DataFrame(df).isna().sum().sum())


def log_step(etape: str, before, after, parametre: str = "", path=None) -> pd.DataFrame:
    """Ajoute une ligne au journal pour la transformation ``before -> after``."""
    path = config.PREP_LOG if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "etape": etape,
        "lignes_avant": len(before),
        "lignes_apres": len(after),
        "nan_avant": _nan(before),
        "nan_apres": _nan(after),
        "parametre": parametre,
    }
    if path.exists() and path.stat().st_size > 0:
        log = pd.read_csv(path, keep_default_na=False)
        for c in COLUMNS:
            if c not in log.columns:
                log[c] = ""
        hit = log["etape"] == etape
        if hit.any():                      # remplace en place : l'ordre reste chronologique
            for k, v in row.items():
                log.loc[hit, k] = v
        else:
            log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)
    else:
        log = pd.DataFrame([row], columns=COLUMNS)
    log[COLUMNS].to_csv(path, index=False)
    return log


def read_log(path=None) -> pd.DataFrame:
    path = config.PREP_LOG if path is None else path
    return pd.read_csv(path)
