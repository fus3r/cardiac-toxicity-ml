# Projet P15 — commandes utilitaires
# Utilisation : make <cible>

PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
PIP := .venv/bin/pip
SMOKE_OUTPUT ?= results/synthetic_smoke.json

.PHONY: help setup notebooks dl-demo test smoke synthetic-result clean

help:
	@echo "Cibles disponibles :"
	@echo "  setup      Cree l'environnement .venv et installe les dependances"
	@echo "  notebooks  Lance JupyterLab sur les notebooks d'analyse"
	@echo "  dl-demo    Entrainement DL rapide de demonstration (echantillon reduit)"
	@echo "  test       Lance les tests unitaires sans donnees confidentielles"
	@echo "  smoke      Execute le pipeline miniature sur donnees synthetiques"
	@echo "  synthetic-result  Regenere le resultat JSON synthetique versionne"
	@echo "  clean      Supprime les caches Python et fichiers systeme"

setup:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

notebooks:
	$(PYTHON) -m jupyterlab EDA/notebooks

dl-demo:
	$(PYTHON) DL/dl_cardiac.py --model cnn3d --features clinical --data mask --limit 200 --epochs 5

test:
	$(PYTHON) -m unittest discover -s tests -p 'test_*.py'

smoke:
	$(PYTHON) DL/dl_cardiac.py --synthetic --synthetic-samples 48 \
		--model mlp --features clinical --cv group --folds 4 --epochs 1 \
		--patience 1 --batch 8 --device cpu --no-plots --deterministic \
		--output-json $(SMOKE_OUTPUT)

synthetic-result:
	$(MAKE) smoke SMOKE_OUTPUT=results/synthetic_smoke.json

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name .ipynb_checkpoints -prune -exec rm -rf {} +
	find . -name '.DS_Store' -delete
