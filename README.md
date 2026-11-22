# Mini-projet AML313 · Sujet 3 — Imputer et prévoir la pollution de l'air

Master DEML · SupNum · Module AML313 (séries temporelles de capteurs IoT)

📄 **Article :** [`reports/article.pdf`](reports/article.pdf)

Binôme : Ahmedou Bemba Ahmedou Salem (22024) · Vatma El Wavi (22035)

**Question métier :** combler les trous de façon fiable, puis prévoir le NO₂ à 6 h.

**Données :** [UCI Air Quality](https://archive.ics.uci.edu/dataset/360/air+quality) — 9 357 moyennes
horaires d'un capteur multigaz dans une ville italienne (10/03/2004 → 04/04/2005), valeurs manquantes
codées −200.

## Lancer (une seule commande)

```bash
git clone https://github.com/Fatma22035/projet-air-quality-groupe3.git
cd projet-air-quality-groupe3
make all
```

`make all` crée l'environnement figé (`.venv`, `requirements.txt`), télécharge les données si elles sont
absentes, lance les tests anti-fuite, puis ré-exécute les deux notebooks (environ 10 à 15 minutes).

| Commande | Effet |
|---|---|
| `make all` | tout : environnement, données, tests, notebooks 01 et 02 |
| `make test` | tests anti-fuite seulement (`pytest`) |
| `make imputation` | partie 1 seulement (notebook 01) |
| `make prevision` | partie 2 seulement (notebook 02) |
| `make clean` | supprime figures, tableaux et journal régénérables |
| `make help` | liste des cibles |

Prérequis : Python ≥ 3.10 et `make`. Graine fixée : `SEED = 42` (`src/config.py`).

## Découpage chronologique

| Bloc | Période | Rôle |
|---|---|---|
| train | 10/03/2004 → 30/11/2004 | apprentissage, paramètres d'imputation |
| *gap* | 48 h | aucune cible ni aucun lag ne chevauche deux blocs |
| validation | 03/12/2004 → 15/01/2005 | comparaison des modèles |
| *gap* | 48 h | |
| test | 18/01/2005 → 04/04/2005 | **évaluation unique** du modèle retenu |

## Résultats principaux

**Partie 1 — imputation (Ahmedou)**
* Mécanisme des manquants : MAR plausible (trou programmé à 3 h, pannes longues en été) ; MCAR rejeté.
* Meilleure imputation **causale** : filtre de Kalman avec capteurs PT08 (MAE 9 à 17 µg/m³ selon la
  longueur du trou, contre 15 à 43 pour ffill).
* Dérive des capteurs PT08 à partir de novembre 2004 ; une re-calibration glissante la corrige en partie.

**Partie 2 — prévision du NO₂ à 6 h (Vatma)**

| Méthode | MAE validation | MAE validation glissante (7 mois) | MAE test [IC 95 %] |
|---|---|---|---|
| Naïve saisonnière 24 h (baseline) | 26,0 | 27,5 | 34,4 [30,3 ; 38,2] |
| **Ridge (modèle retenu)** | **20,3** | **21,3** | **27,4 [24,3 ; 30,3]** |

* Gain sur le test : **−20 % d'erreur** par rapport à la baseline (IC 95 % : 13 à 27 %),
  Diebold-Mariano p < 0,001.
* Ridge retenu par une règle fixée avant les résultats : aussi précis que le gradient boosting
  (p = 0,80), plus simple et plus robuste au changement de régime de l'hiver.
* Le ré-entraînement mensuel absorbe la dérive des capteurs.

## Structure du dépôt

| Fichier | Rôle |
|---|---|
| `src/config.py` | configuration commune : `SEED`, `TARGET`, `HORIZON = 6`, `TRAIN_END`, `VAL_END`, `GAP_HOURS = 48` |
| `src/data.py` | `load_raw()`, `clean()`, `split()` (partie 1), `split_with_gap()` (partie 2) — seule façon de lire le CSV |
| `src/prep_log.py` | journal de préparation partagé → `reports/prep_log.csv` |
| `src/imputation.py` | partie 1 : diagnostic, méthodes d'imputation, benchmark, `impute_online()` (causale) |
| `src/drift.py` | partie 1 : dérive des capteurs |
| `src/plots.py` | figures communes |
| `src/features.py` | partie 2 : 46 caractéristiques causales en 9 groupes, cible y(t + 6) |
| `src/model.py` | partie 2 : Ridge, gradient boosting, ablation |
| `src/validation.py` | partie 2 : validation glissante, Diebold-Mariano, bootstrap par blocs |
| `tests/` | tests anti-fuite : imputation et caractéristiques causales, cibles dans leur bloc |
| `notebooks/01_diagnostic_imputation.ipynb` | partie 1 complète (déjà exécutée) |
| `notebooks/02_prevision.ipynb` | partie 2 complète (déjà exécutée) |
| `reports/figures/` | figures de l'article (régénérées par `make all`) |
| `reports/tables/` | tableaux de résultats (CSV) |
| `reports/prep_log.csv` | journal de préparation (étapes 01 à 11) |

## Règles anti-fuite appliquées

* découpage chronologique avec gap de 48 h, jamais aléatoire ;
* aucune fenêtre centrée, aucune interpolation ni lisseur appliqué à toute la série pour entraîner ;
* paramètres d'imputation et modèles ajustés sur le passé seulement ;
* cibles toujours **mesurées**, jamais imputées ;
* modèle choisi par une règle écrite avant les résultats ; **test exécuté une seule fois**.