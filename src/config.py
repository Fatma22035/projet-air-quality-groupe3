# Mini-projet AML313 · Sujet 3 — une commande pour tout réexécuter : `make all`
# (sur une machine neuve : git clone … && cd … && make all)

PYTHON ?= python3
VENV   ?= .venv
PY      = $(VENV)/bin/python
PIP     = $(VENV)/bin/pip
NBEXEC  = $(PY) -m nbconvert --to notebook --execute --inplace \
          --ExecutePreprocessor.timeout=3600 --ExecutePreprocessor.kernel_name=aml313

.PHONY: all demo venv install data test imputation prevision clean help

all: install data test imputation prevision   ## tout : environnement, données, tests, notebooks
	@echo "OK : figures dans reports/figures, tableaux dans reports/tables, journal reports/prep_log.csv"

demo:                                          ## version rapide pour la soutenance (5 répétitions au lieu de 30)
	AML_FAST=1 $(MAKE) all

help:                                          ## liste des cibles
	@grep -E '^[a-z]+:.*##' Makefile | sed 's/:.*##/ :/'

$(VENV)/bin/activate:
	$(PYTHON) -m venv $(VENV)

venv: $(VENV)/bin/activate

install: venv                                  ## environnement figé (requirements.txt)
	$(PIP) install -q --upgrade pip
	$(PIP) install -q -r requirements.txt
	$(PY) -m ipykernel install --sys-prefix --name aml313 > /dev/null

data: install                                  ## télécharge AirQualityUCI.csv si absent
	$(PY) -c "from src.data import download; print(download())"

test: install data                             ## tests anti-fuite (imputation et features causales)
	$(PY) -m pytest -q tests

imputation: install data                       ## partie 1 (Ahmedou) : diagnostic, imputation, dérive
	rm -f reports/prep_log.csv
	$(NBEXEC) notebooks/01_diagnostic_imputation.ipynb

prevision: install data                        ## partie 2 (Vatma) : features, modèles, validation, test final
	$(NBEXEC) notebooks/02_prevision.ipynb

clean:                                         ## supprime les sorties régénérables
	rm -rf reports/figures/*.png reports/tables/*.csv reports/prep_log.csv .pytest_cache
