# One-command entry points (see README, "Final exam: reproduce the paper").
PY ?= python

.PHONY: tables experiments experiments-tfidf data paper test all

tables:            ## recompute every table, figure and number of the paper from the versioned scores (~10 s)
	$(PY) -m src.revision_analysis

data:              ## download TweetEval-hate and NoisyHate
	$(PY) scripts/download_data.py
	test -d data/raw/NoisyHate || git clone https://github.com/YiranYe/NoisyHate data/raw/NoisyHate

experiments-tfidf: ## re-score the two TF-IDF models (~4 min on a laptop CPU)
	$(PY) scripts/revision_experiments.py --models tfidf_word_lr tfidf_char_lr

experiments:       ## re-score ALL models from scratch on this machine incl. RoBERTa (~75 min on an 8-core laptop CPU, needs huggingface.co)
	$(PY) scripts/revision_experiments.py --fresh

paper: tables      ## compile paper/main.pdf (needs a LaTeX installation with IEEEtran)
	cd paper && latexmk -pdf -interaction=nonstopmode main.tex

test:
	$(PY) -m unittest discover -s tests -v

all: data experiments tables paper
