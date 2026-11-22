# Mini-projet AML313 · Sujet 3 — socle commun + partie 1 (pour Vatma)

Binôme : Ahmedou Bemba Ahmedou Salem (22024) · Vatma El Wavi (22035)

Ce dépôt contient le socle commun et la partie 1 (imputation). La partie 2 (prévision du NO₂ à 6 h)
s'ajoute dans `src/features.py`, `src/model.py` et `notebooks/03_prevision.ipynb` (branche `partie2-prevision`).

## Lancer

```bash
make all      # environnement figé, données, notebooks (02 puis 03 s'il existe)
```

Prérequis : Python ≥ 3.10 et `make`. Les données sont déjà dans `data/raw/AirQualityUCI.csv`.

## Fichiers

| Fichier | Rôle |
|---|---|
| `src/config.py` | configuration commune : `SEED=42`, `TARGET`, `HORIZON=6`, `TRAIN_END`, `VAL_END`, `GAP_HOURS=48` (ne pas modifier sans prévenir) |
| `src/data.py` | `load_raw()`, `clean()`, `split()` — seule façon de lire le CSV |
| `src/prep_log.py` | `log_step(etape, avant, apres, parametre)` → ajoute une ligne à `reports/prep_log.csv` |
| `src/imputation.py` | `impute_online()` (imputation causale) + méthodes de la partie 1 |
| `src/drift.py`, `src/plots.py` | utilisés par le notebook 02 |
| `notebooks/02_imputation.ipynb` | partie 1 complète (déjà exécutée : résultats lisibles directement) |
| `reports/figures/` | 10 figures de la partie 1 pour le rapport (régénérées par `make all`) |

## Utilisation dans la partie 2

```python
from src.data import load_raw, clean, split
from src.imputation import impute_online
from src.prep_log import log_step

df = clean(load_raw())
X = impute_online(df, method="kalman_exog_filter", cols=["NO2(GT)"], indicator=True)
X = impute_online(X, method="kalman_filter",
                  cols=["CO(GT)", "NOx(GT)", "PT08.S1(CO)", "PT08.S3(NOx)", "PT08.S4(NO2)", "T", "RH", "AH"])
log_step("10_features_...", avant, apres, "paramètres")   # tes étapes dans le journal partagé
```

* `method` : `"ffill"` | `"profile_past"` | `"kalman_filter"` | `"kalman_exog_filter"` (le meilleur
  en temps réel pour NO₂ : MAE 9 à 17 µg/m³ selon la longueur du trou, contre 15 à 43 pour ffill).
* Paramètres estimés jusqu'à `TRAIN_END` seulement : on peut l'appliquer à toute la série puis découper.
* `indicator=True` ajoute `NO2(GT)_manquant` (à garder comme variable).
* `limit=k` : n'impute que les k premières heures d'un trou (pour exclure les trous longs).

## Deux points importants pour la partie 2

1. **Ne jamais évaluer sur une cible imputée** : la cible `NO2(GT)` à t + 6 doit être la valeur
   mesurée ; les lignes où elle manque sont exclues du calcul de MAE / MASE.
2. **Dérive des capteurs** : à partir de novembre 2004, le capteur PT08.S4 dérive (la calibration du
   printemps sous-estime le NO₂ de 50 à 100 µg/m³). **Toute la période de test est dans ce régime.**
   Préférer des variables relatives et causales (`x(t) − x(t−24)`, normalisation sur une fenêtre
   passée) et un ré-entraînement glissant plutôt que les niveaux bruts des capteurs.

Règles anti-fuite : jamais `rolling(..., center=True)`, jamais d'`interpolate()` ou de lisseur sur
toute la série, tout ajustement sur le train seulement, test lu une seule fois.
