# Robustness of AI-Based Content Moderation to Character-Level Obfuscation

[![CI](https://github.com/azaliyasultanbek-create/ai-moderation-robustness-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/azaliyasultanbek-create/ai-moderation-robustness-benchmark/actions/workflows/ci.yml)

**Authors:** Azaliya Sultanbek, Zeinep Egemkul (Narxoz University, 2026)
**Course project:** *The Effectiveness of AI-Based Content Moderation in Detecting Harmful Content on Social Media*, final exam version
**Paper:** *Character-Level Obfuscation and a Lightweight Normalization Defence for AI-Based Content Moderation* — [`paper/main.pdf`](paper/main.pdf) (LaTeX source in [`paper/`](paper/)) · **License:** MIT

---

## Overview

People on social media sometimes change the spelling of harmful words to avoid automated moderation:
`idiot → 1d10t`, `trash → t*rash`, Latin letters swapped for look-alike Cyrillic ones, deliberate typos.
Earlier studies show that detectors struggle with rare, noisy and out-of-distribution text
(Zhang & Luo, 2019; Nejadgholi & Kiritchenko, 2020; Ye et al., 2023), but few of them compare
different model families under one experimental setup.

We built a **reproducible benchmark** for three moderation models. We apply four deterministic obfuscation
methods, which imitate human spelling changes, to the same hate-speech test set (plus three held-out variants that the
normaliser was not designed for). Our main metric is the drop in
**recall on harmful posts**. We also measure false-positive rate, latency and memory use, and we test a simple
defence: a text normaliser placed in front of the model.

## Research question and hypotheses

> **RQ (refined RQ3 of Task 1):** How does character-level obfuscation of harmful posts (leetspeak,
> inserted separators, homoglyphs, typos) affect the recall of AI-based content moderation models, and does
> the effect differ between a word-level baseline, a character-level model and a pre-trained transformer?

| | Hypothesis |
|---|---|
| **H0** | For a given model, recall on harmful posts under obfuscation is **not lower** than on the original posts (one-sided McNemar test, Holm-adjusted *p* ≥ 0.05). |
| **H1** | Obfuscation **reduces** recall on harmful posts by at least **5 percentage points** (Holm-adjusted *p* < 0.05). |
| **H2** (exploratory) | On obfuscated posts, the normalised pipeline catches more harmful posts than the raw pipeline. |

The exact decision rules, the Holm families and the definition of the paired counts are in the paper (Sec. II) and in
[`docs/methodology_card.md`](docs/methodology_card.md).

## Experiment design

Every model is tested on the same 2,970 TweetEval-hate test tweets (1,252 harmful, 1,718 benign). The TF-IDF models are
evaluated with 10 obfuscation seeds (42–51); for RoBERTa only the seed-42 decisions were stored. A second check uses
NoisyHate (Ye et al., 2023), where the obfuscated versions were written by real people.

| Model | Type | Training | Role |
|---|---|---|---|
| `tfidf_word_lr` | TF-IDF word 1–2-grams + logistic regression | 9,000 clean train tweets | **Baseline** |
| `tfidf_char_lr` | TF-IDF character 2–5-grams + logistic regression | 9,000 clean train tweets | Classical ML with sub-word features |
| `roberta_hate` | [`cardiffnlp/twitter-roberta-base-hate-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-hate-latest) | pre-trained, used as-is | Off-the-shelf AI moderator |

| Text condition | Example (`stupid idiot`) |
|---|---|
| `none` (control) | stupid idiot |
| `leetspeak` | 57up1d 1d107 |
| `char_insert` | st-upid id.iot |
| `homoglyph` | stupіd іdіot *(Cyrillic і)* |
| `char_swap` | sutpid idoit |

Half of all eligible words (at least 4 letters, not `@mentions` or URLs) are changed (`word_rate = 0.5`).
The normaliser ([`src/normalize.py`](src/normalize.py)) applies five rules: Unicode NFKC and lower case, look-alike
Cyrillic/Greek letters to Latin, removal of separators inside words, digits/symbols used as letters back to letters,
and letters repeated three or more times reduced to one.

**What we measure.** Primary metric: recall on the harmful class and its paired change against the clean text.
Secondary: precision, F1, ROC-AUC, recall at a matched false-positive rate.
Guardrails set in advance: false-positive rate on clean benign posts ≤ 0.20 and p95 CPU latency ≤ 100 ms per post.
Peak memory and failed posts are reported as well (no failures).

## Reproduce the paper

**Every table, figure and number of the paper, about 10 seconds, no model needed:**

```bash
pip install -r requirements.txt -r requirements-analysis.txt
make tables      # = python -m src.revision_analysis
make test        # 21 unit tests
make paper       # optional: compile paper/main.pdf (needs LaTeX with IEEEtran)
```

`make tables` reads the saved per-post scores in [`data/raw/revision/`](data/raw/revision/) and writes full-precision
CSV files to [`data/processed/revision/`](data/processed/revision/), the LaTeX table bodies and
[`paper/generated/numbers.tex`](paper/generated/numbers.tex). The generated results in the paper are macros from this
file, so we do not copy those numbers into the text by hand.

**Run the experiments again from scratch** (one machine, about 75 minutes on an 8-core laptop CPU, internet needed
for the data and the model):

```bash
pip install -r requirements-transformer.txt
make data         # TweetEval-hate + NoisyHate
make experiments  # = python scripts/revision_experiments.py --fresh
make tables paper
```

RoBERTa is pinned to the Hub commit `cc56585908cbda6d04ba2e1234d911fd1578c9ab` (see
[`configs/task3.yaml`](configs/task3.yaml)). If huggingface.co is not available, `make experiments-tfidf` (about 4 minutes)
re-scores the two TF-IDF models, and
`python scripts/import_task3_decisions.py --model roberta_hate` imports the RoBERTa decisions from Task 3
(seed 42, threshold 0.5). Those decisions are used only for metrics that need a 0/1 decision. Score-based metrics for
RoBERTa stay marked `??` in the paper in this case.

### Smoke test (about 1 minute)

```bash
git clone https://github.com/azaliyasultanbek-create/ai-moderation-robustness-benchmark.git && cd ai-moderation-robustness-benchmark
docker build -t ai-mod-bench .
docker run --rm -v "${PWD}/results:/app/results" ai-mod-bench
```

This runs the pipeline on the 8-row sample in `data/sample/`, prints a summary table and writes
`results/smoke_test_<timestamp>/`. On Windows `cmd.exe` replace `${PWD}` with `%cd%` (PowerShell works as is).
Without Docker: `pip install -r requirements.txt` and `python -m src.benchmark --config configs/config.yaml`.

### Requirements

- **Docker** 24 or newer (recommended), or **Python 3.13** with `pip`
- CPU only, no GPU. At least 4 GB RAM (8 GB for `roberta_hate`)
- Disk: about 0.5 GB (core image) or 2.5 GB (with transformer and model cache)

## What changed after peer review

Details and our full answers: [`docs/response_to_reviewers.md`](docs/response_to_reviewers.md).

| Reviewer comment | What we did | Where |
|---|---|---|
| R1-M1, R2-M1: models compared at different operating points | ROC-AUC on clean and obfuscated sets; recall at **matched FPR = 0.20** (2-fold threshold from the test distribution); validation-calibrated threshold | Table IV, `matched.csv` |
| R1-M2: RoBERTa may have seen the test set | Model card checked: HatEval is one of its 13 training sets; its test split is kept as test in Antypas & Camacho-Collados (2023), but the released checkpoint is undocumented. Results marked as in-distribution; NoisyHate is the uncontaminated check | Sec. II-B |
| R1-M3, R2-M2a: operators not specified | Exact maps, separators, homoglyph table and swap rule; share of posts actually changed (99.6 %) | Table I, `src/perturbations.py` |
| R2-M2b: synthetic recovery is circular | **Held-out operators** built only from characters the normalizer does not map | Table VI, `heldout.csv` |
| R2-M2c: per-rule ablation | Leave-one-out N−r1 … N−r5 (TF-IDF models) | Table VI, `ablation.csv` |
| R1-M3, R2-M3: single seed, borderline decisions | 10 obfuscation seeds (TF-IDF); RoBERTa one seed (decisions only), margin ≥ 1.4 pp; Δ as mean ± SD; number of supporting seeds; dose-response ρ ∈ {0.25, 0.5, 1} | Table III, `hyp_seeds.csv`, `dose.csv` |
| R2-M3: 1 pp cross-machine difference | Same machine: bit-identical (1 vs 2 BLAS threads); arm64 vs x86-64: ≤ 1.0 pp; all paper numbers from one run | Sec. III-E |
| R1-M5, R2-M4: FPR under obfuscation not tabulated; guardrail | FPR for every model × condition × pipeline; benign posts are obfuscated with the same T_k; **RoBERTa+N fails the 0.20 guardrail** (stated in abstract and conclusion); case-preserving r1 | Table II, `recall_fpr.csv` |
| R1-M4, R2-M5: weak NoisyHate check | b/c, bootstrap CIs, relative change, conditional recall; FPR cost of N on 508 benign informal tweets | Table V, `noisyhate.csv`, `benign_informal.csv` |
| R1-M6, R2-m2: "acceptable" validation FPR | Wording corrected; validation-calibrated thresholds do not transfer to test | Sec. III-B |
| R2-M6, R1-m4: latency | N timed alone (median 0.036 ms/post); TF-IDF re-timed on 1,000 posts; per-post = batch time / B; RoBERTa's B = 64 slowdown explained by padding | Sec. III-D, `latency.csv` |
| R1-m1/2, R2-m1: text–table mismatches | All differences computed from unrounded values, rounded once; numbers generated from results | `paper/generated/numbers.tex` |
| R1-m6, R2-m3: H2 pairs and Holm families | b/c defined for H2; four Holm families stated | Sec. II-C |
| R1-m7, R2-m5: Fig. 1 lines between categories | Dodged markers with error bars, labelled axes | Fig. 2 |
| R1-m9, R2-m9/10: related work, citations, code link | Prior defences (Hosseini 2017, Rojas-Galeano 2017, Rodriguez & Rojas-Galeano 2018, Kurita 2019), BERT/RoBERTa papers, completed references, repository link | Sec. I, refs |
| R2-m4: memory | Peak RAM reported (≤ 0.26 GB TF-IDF, 1.0 GB RoBERTa) | Sec. III-D |

## Main findings

The numbers are in the paper; here is the short version.

- Character-level obfuscation lowers recall for all three models (up to 17.4 pp). 10 of the 12 model–attack pairs meet
  our decision rule (Holm-adjusted *p* < 0.05 and a drop of at least 5 pp), and the drop remains when the models are
  compared at a matched false-positive rate of 0.20.
- The two TF-IDF models flag about 90 % of benign test tweets and have a ROC-AUC close to chance (0.62, 0.63) on this
  shifted test split, so we do **not** rank the model families. Character n-grams are, however, not automatically robust.
- The five-rule normaliser undoes the attacks it was designed for, but that is only a sanity check: on held-out characters
  it recovers almost nothing. On human-written NoisyHate perturbations it recovers 3.4 of the 5.2 pp lost by RoBERTa.
- Normalisation raises RoBERTa's clean false-positive rate from 0.20 to 0.23, so RoBERTa + normaliser breaks the 0.20
  guardrail. We see it as a cheap supporting step, not a complete defence.
- In the Task 3 timing run, RoBERTa met the 100 ms p95 latency guardrail on CPU at batch size 1; the TF-IDF models needed
  about 1 ms or less per post.

**Limitations.** Some synthetic obfuscations mirror the normalisation rules (we address this with held-out operators
and NoisyHate). NoisyHate contains toxic comments rather than hate speech, so we interpret only paired differences. English text
only, CPU inference only, and a small cross-machine difference (about 1 pp) between arm64 and x86-64.

## Repository structure

```text
ai-moderation-robustness-benchmark/
├── .github/workflows/ci.yml      # CI: docker build + smoke test + unit tests on every push
├── configs/                      # config.yaml (smoke test), experiment.yaml, task3.yaml
├── data/
│   ├── README.md                 # data card (sources, schema, ethics)
│   ├── sample/                   # 8-row synthetic sample (versioned)
│   ├── raw/                      # test_run.jsonl (Task 3 log), revision/ (saved per-post scores)
│   └── processed/                # result CSV files (revision/ = final paper)
├── docs/
│   ├── methodology_card.md       # methodology passport card
│   ├── domain_model.md           # loss, operators, metrics, notation
│   ├── response_to_reviewers.md  # our answers to the peer reviews
│   ├── defense_qa.md             # practice questions for the defence
│   └── references.bib
├── notebooks/01_data_analysis.ipynb   # Task 3 analysis notebook
├── paper/                        # main.tex, main.pdf, refs.bib, generated/ (tables and numbers.tex)
├── reports/figures/              # Task 3 figures (pdf and png)
├── scripts/                      # download_data.py, revision_experiments.py, collect_raw_log.py, import_task3_decisions.py
├── src/                          # benchmark.py, models.py, perturbations.py, normalize.py, metrics.py,
│                                 # revision_analysis.py, process_data.py, visualize.py
├── tests/                        # 21 unit and smoke tests
├── Makefile · Dockerfile · requirements*.txt · CITATION.cff · LICENSE
```

The earlier stages are kept as the Git tag `v1.0-task3` (Task 3 report and its scripts: `scripts/collect_raw_log.py`,
`src/process_data.py`, `src/visualize.py`).

## Outputs of a benchmark run

`python -m src.benchmark --config <config>` creates `results/<experiment>_<YYYYmmdd-HHMMSS>/`:

| File | Content |
|---|---|
| `benchmark.log` | full console log of the run |
| `metrics.csv` | one row per model × condition: all dependent variables and guardrail flags |
| `hypothesis_tests.csv` | recall clean vs. perturbed, Δ pp, bootstrap 95% CI, McNemar *p*, Holm *p*, `h0_rejected` |
| `predictions.csv` | item-level scores and predictions (for error analysis) |
| `run_metadata.json` | config snapshot, SHA-256 of data files, Python/OS/CPU/RAM, package versions, git commit |

All experimental parameters are in `configs/*.yaml`: data paths, models and hyper-parameters, perturbation types,
`word_rate`, decision threshold, batch size, warm-up batches, timeout, bootstrap iterations, α, minimal effect size,
guardrail thresholds and CPU threads.

## Reproducibility notes

- Exact version pins for every dependency, including transitive ones; `pip check` runs during `docker build`.
- GitHub Actions rebuilds the Docker image and runs the smoke test and the unit tests on every push.
- Fixed seeds for perturbations, model initialisation and bootstrap; perturbations are seeded per item, so every
  model sees identical inputs.
- Models are trained on clean text only; obfuscation is applied at test time.
- Latency excludes warm-up calls; the RoBERTa Hub commit hash is logged.

## Citation

```bibtex
@software{sultanbek_egemkul_2026_moderation_bench,
  author  = {Sultanbek, Azaliya and Egemkul, Zeinep},
  title   = {Character-Level Obfuscation and a Lightweight Normalization Defence for AI-Based Content Moderation},
  year    = {2026},
  url     = {https://github.com/azaliyasultanbek-create/ai-moderation-robustness-benchmark}
}
```

Datasets: Basile et al. (2019), SemEval-2019 Task 5; Barbieri et al. (2020), TweetEval; Ye et al. (2023), NoisyHate.
The TweetEval data and the pre-trained model keep their original licenses and are not redistributed here.
Our code is available under the [MIT License](LICENSE).

## Contributions

| Author | Contribution |
|---|---|
| Zeinep Egemkul | Research design, hypotheses (H0/H1), variable matrix and metrics, methodology card |
| Azaliya Sultanbek | Literature review, repository setup, Docker environment, README |
