# Response to reviewers: Paper P267 (camera-ready)

*Character-Level Obfuscation and a Lightweight Normalization Defence for AI-Based Content Moderation*
Azaliya Sultanbek, Zeinep Egemkul

We thank both reviewers. Both recommended **Major Revision** for the same three core reasons:
(1) model families were compared at very different operating points, (2) the synthetic benefit of the
normalizer was circular and the operators were not specified, and (3) decisions rested on one seed.
Every requested analysis was run. We re-ran the experiment and now store **per-post scores** (not only
0/1 decisions), so threshold-free and matched-FPR metrics can be recomputed. Every number in the text is
generated from the result files (`paper/generated/numbers.tex`), which also fixes the text–table mismatches.

Two results changed our conclusions, and we report them openly:
* At a matched FPR, the TF-IDF models turned out to be **near chance** on the test split (ROC-AUC 0.62 and 0.63).
  We therefore **withdraw the family ranking** (old claim ii) and keep only the robust effect of obfuscation.
* On **held-out** attacks the normalizer recovers almost nothing (≤ 0.8 pp), so its synthetic recovery is
  presented as a sanity check only. The **NoisyHate** result is now the main evidence, and the fact that
  **RoBERTa+N fails the FPR guardrail** (0.23 > 0.20) is stated in the abstract and the conclusion.

Section, table and figure numbers refer to the revised paper.

---

## Reviewer 1

| # | Comment | Response | Location |
|---|---|---|---|
| M1 | Families compared at non-comparable operating points; add matched thresholds and threshold-free metrics | Added ROC-AUC on clean and obfuscated sets, and recall at a matched FPR of 0.20. The threshold comes from the other half of the clean test set (2-fold, stratified), as R1 suggested ("held-out split drawn from the test distribution"). We also report the validation-calibrated threshold. RoBERTa's default τ = 0.5 already gives a clean FPR of 0.20, so its results are at the matched point (mean drop 8.1 pp); its ROC-AUC is not available because the original run stored only decisions. The drops persist at matched FPR (7.8–17.2 pp, TF-IDF). TF-IDF AUC is 0.62/0.63, so the family conclusion was rewritten: no ranking is claimed. | Sec. II-C, III-B, Table IV, Abstract, Conclusion (ii) |
| M2 | Possible test-set contamination of RoBERTa | Model card checked: HatEval is one of 13 training datasets. Antypas & Camacho-Collados (2023) keep the original HatEval test split, but the training data of the released checkpoint are undocumented, so exposure cannot be excluded. RoBERTa's TweetEval results are marked "in-distribution at best". NoisyHate is not among the 13 datasets and is used as the uncontaminated check. Fine-tuning on TweetEval-train only was beyond our CPU budget (stated as a limitation). Model pinned to commit `cc56585`. | Sec. II-B, IV |
| M3 | Operators not specified; one seed; share of changed posts; dose-response; 1 pp cross-machine difference | Table I now defines every operator (maps, separators, homoglyph table with code points, adjacent swap that keeps the first and last letter). 99.6 % of harmful posts are changed. 10 seeds for the TF-IDF models, Δ as mean ± SD, number of supporting seeds (Table III). RoBERTa has one seed (only its decisions were stored); its supported pairs clear 5 pp by ≥ 1.4 pp, more than twice the largest TF-IDF seed SD (0.8 pp). Dose-response ρ ∈ {0.25, 0.5, 1.0} (e.g. Char LR / leet: 90.1 % → 50.3 %). Cross-machine check: same machine bit-identical (1 vs 2 BLAS threads); arm64 vs x86-64 ≤ 1.0 pp, attributed to platform numerical libraries; all numbers now come from one run. | Table I, II-A, II-C, III-A, III-E, Table III, `dose.csv` |
| M4 | NoisyHate weak: low recall, CIs, conditional recall, margin | Added b/c, bootstrap CIs, relative change, and conditional recall on posts detected in clean form. We state explicitly that the CI of the RoBERTa H1 drop contains the 5 pp threshold, so that decision is fragile. A hate-labelled human-perturbed set does not exist publicly (future work). | Table V, Sec. III-C, IV |
| M5 | FPR under obfuscation: procedure and table | Sec. II-A states that T_k is applied to all test posts, harmful and benign. Table II reports recall / FPR for every model × condition × pipeline. | Sec. II-A, Table II |
| M6 | "Acceptable" validation FPR of 0.30 contradicts the 0.20 guardrail | Wording removed. We explain τ = 0.5 as the natural cut-off of class-balanced models and show that calibrating to FPR 0.20 on validation gives a test FPR of 0.81/0.87 (validation–test shift). | Sec. II-C, III-B |
| m1, m2 | 4.9 vs 5.0, 2.9 vs 3.0, 5.1 vs 5.2, 3.3 vs 3.4 | All differences computed from unrounded values and rounded once; numbers are generated, not typed. Rounding convention stated. | Sec. II-C, `numbers.tex` |
| m3 | "Clean level" overstated for +N | Now "the clean recall of the +N pipeline", with an explanation that N exactly inverts these operators (N(T_k(x)) = N(x)). | Sec. III-C |
| m4 | RoBERTa latency higher at B = 64 than at B = 8 | Explained by padding short tweets to the longest one in the batch; per-post = batch time / B; N timed alone. | Sec. III-D, `latency.csv` |
| m5 | p95 baseline or +N? | Latency is reported per pipeline in the text and in `latency.csv`; the guardrail refers to the base pipeline at B = 1. | Sec. III-D |
| m6 | b and c for H2 | Defined explicitly: b = obfuscated posts detected with +N but missed by the base pipeline. | Sec. II-C |
| m7 | Fig. 1 lines between categories, no x-axis title | Replaced with dodged markers and error bars, without lines; axes labelled. | Fig. 2 |
| m8 | No repository link | Public link in the author block. | Title block |
| m9 | Prior defences missing | Added Hosseini et al. 2017, Rojas-Galeano 2017, Rodriguez & Rojas-Galeano 2018, Kurita et al. 2019, and how our lexicon-free, training-free normalizer differs. | Sec. I |
| m10 | Refs [3]–[5] incomplete | Volume, issue, pages or article numbers added (verified via Crossref). | References |

## Reviewer 2

| # | Comment | Response | Location |
|---|---|---|---|
| M1 | Confounded operating points | See R1-M1 (matched FPR 0.20, ROC-AUC, PR-AUC in `matched.csv`). Claim (ii) rewritten in the Abstract and Conclusion. | Table IV |
| M2a | Operator table | Table I. | Table I |
| M2b | Held-out variants not covered by N | Three held-out operators: leet with ^ € ! () § + \|; separators space / zero-width space / slash / tilde; homoglyphs U+0251, U+04BD, U+0585, U+0131, U+A731, U+0578, U+057D. Base drops are similar (3.9–13.2 pp), but N recovers ≤ 0.8 pp, so the synthetic recovery is circular. A unit test checks that no held-out character is mapped by N, so the result holds for any detector, RoBERTa included. | Table VI, Sec. III-C, `tests/test_revision.py` |
| M2c | Per-rule ablation | Leave-one-out N−r1 … N−r5 on NoisyHate and on each synthetic attack (TF-IDF models; RoBERTa's scores were not stored). r5 (repeats) and r4 (digits) carry most of the human-text gain for TF-IDF. | Table VI, `ablation.csv` |
| M2d | Abstract: synthetic as sanity check, NoisyHate as main evidence | Done. | Abstract, Sec. III-C |
| M3 | Seeds; borderline decisions; mutable checkpoint | 10 seeds for TF-IDF; RoBERTa one seed, margin ≥ 1.4 pp (see R1-M3); Char LR / insert is supported in 9 of 10 seeds and is named borderline. Checkpoint pinned to commit `cc56585908cbda6d04ba2e1234d911fd1578c9ab`. | Table III, Sec. II-B |
| M4 | RoBERTa+N breaks the FPR guardrail; FPR table; benign obfuscation; case-preserving r1 | Stated in bold in Sec. III-D and in the Abstract and Conclusion. Full FPR table in Table II. Case-preserving r1 was run for the TF-IDF models; for RoBERTa it is named as the direct test of our lower-casing explanation and left as future work. | Abstract, Sec. III-D, Table II |
| M5 | NoisyHate power; benign informal control | b/c, CIs, relative change (RoBERTa −39 %). FPR cost of N on 508 benign test tweets with digits, repeated letters or emoticons: TF-IDF unchanged, RoBERTa 0.15 → 0.19. Holm family of 3 stated. | Table V, Sec. III-C, III-D |
| M6 | Latency inconsistencies | N timed alone on 1,000 posts: median 0.036 ms/post (p95 0.08 ms), so the earlier 3.8 ms difference was run-to-run noise. Per-post = batch time / B. TF-IDF latency re-measured on 1,000 posts; RoBERTa's comes from the Task 3 run (128 posts), and its slower B = 64 is explained by padding to the longest tweet. | Sec. III-D |
| m1 | Number mismatches | See R1-m1. | |
| m2 | Guardrail wording | See R1-M6. | Sec. III-B |
| m3 | Holm families | Four families stated: H1 and H2 on TweetEval (12 tests per seed), H1 and H2 on NoisyHate (3 each). | Sec. II-C |
| m4 | Memory | Peak RAM reported. | Sec. III-D |
| m5 | Fig. 1 | Redesigned. | Fig. 2 |
| m6 | Bold meaning in Table III | Bold removed; support is now given as the number of supporting seeds. | Table III |
| m7 | Table IV mixes datasets | Split: NoisyHate (Table V), FPR (Table II), latency (text and `latency.csv`). | |
| m8 | Cyrillic looks identical to Latin | Code points given (e.g. U+0456). | Table I |
| m9 | Ref [3] cited for transformers | BERT and RoBERTa papers added. | Sec. I |
| m10 | Code link | Public repository link. | Title block |

## Note on the camera-ready numbers

The TF-IDF numbers come from the revision run (`scripts/revision_experiments.py`, one machine, per-post scores).
RoBERTa's numbers come from its stored seed-42 decisions at τ = 0.5 (Task 3 run). Its score-based analyses
(ROC-AUC, held-out attacks, rule ablation) are reported as n/a and listed as a limitation.
`make experiments && make tables paper` re-scores RoBERTa and fills those cells automatically.
