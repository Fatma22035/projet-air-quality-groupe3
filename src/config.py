"""Configuration unique du projet (Sujet 3 · AML313).

Règle du binôme : personne ne modifie ce fichier sans prévenir l'autre.
La première section est la configuration commune décidée ensemble ;
les sections suivantes sont propres à chaque partie.
"""
import os
from pathlib import Path

# --------------------------------------------------------------------------
# Configuration commune (décidée ensemble — ne pas modifier seul)
# --------------------------------------------------------------------------
SEED = 42
TARGET = "NO2(GT)"
HORIZON = 6                                    # heures
TRAIN_END = "2004-11-30 23:00"
VAL_END   = "2005-01-15 23:00"
GAP_HOURS = 48                                 # >= horizon + plus longue fenêtre

# --------------------------------------------------------------------------
# Chemins
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
RAW_CSV = DATA_RAW / "AirQualityUCI.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"
PREP_LOG = REPORTS / "prep_log.csv"

# Source officielle + miroir (copie identique du CSV UCI, même nombre de -200)
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"
MIRROR_CSV_URL = ("https://raw.githubusercontent.com/redis-developer/redis-datasets/"
                  "master/redistimeseries/AirQualityUCI/AirQualityUCI.csv")

MISSING_CODE = -200
# NMHC(GT) : ~90 % manquant, mesurée seulement les premières semaines -> abandonnée
DROP_COLS = ("NMHC(GT)",)

# --------------------------------------------------------------------------
# Partie 1 (Ahmedou) : imputation et dérive
# --------------------------------------------------------------------------
GAP_LENGTHS = [1, 3, 6, 12, 24, 72, 168]        # longueurs masquées (h), cf. diagnostic
# Mode démo (make demo) : même pipeline, moins de répétitions, pour tenir dans les 10 min de soutenance
FAST = os.environ.get("AML_FAST") == "1"
N_REPEATS = 5 if FAST else 30                  # répétitions de masquage par longueur
MASKED_HOURS_PER_REP = 600                      # budget d'heures masquées par répétition
MIN_OBS_FRAC = 0.9                              # part minimale de valeurs connues dans un bloc
N_BOOT = 500 if FAST else 2000                  # rééchantillonnages bootstrap pour les IC
GAP_BINS = [0, 1, 3, 6, 24, float("inf")]       # 1 h, 2-3 h, 4-6 h, 7-24 h, > 24 h
GAP_BIN_LABELS = ["1 h", "2–3 h", "4–6 h", "7–24 h", "> 24 h"]

# Dérive : calibration ajustée sur les premiers mois puis suivie mois par mois
DRIFT_FIT_END = "2004-04-30 23:00"
