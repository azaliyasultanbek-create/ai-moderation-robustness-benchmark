# Defence Q&A preparation (3 minutes)

Short answers first (one or two sentences), then a detail if the committee wants more. Numbers match the paper.

## Methodology

**Why McNemar and not a t-test or chi-square?**
The two conditions are the *same* posts, clean and obfuscated, so the data are paired binary outcomes.
McNemar uses only the discordant pairs (b = caught clean but missed obfuscated, c = the reverse). We use the
exact one-sided binomial version because H1 is directional.

**Why Holm and not Bonferroni?**
Holm controls the same family-wise error rate but is uniformly more powerful. Families: H1 and H2 on TweetEval
(12 tests each, per seed) and H1 and H2 on NoisyHate (3 each).

**Why the extra 5 pp rule if the test is already significant?**
With 1,252 harmful posts even a 3 pp drop is highly significant (RoBERTa, insertion). A significant but tiny
effect is not practically meaningful for a platform, so we pre-registered both conditions.

**Why τ = 0.5?**
It is the natural cut-off for class-balanced logistic regression, and it was fixed before the experiment. The
reviewers rightly said that a fixed τ gives very different operating points, so we added matched-FPR and ROC-AUC.

**How exactly is the matched FPR computed? Isn't that tuning on the test set?**
We split the clean test set into two stratified halves, take τ as the 80th percentile of benign scores on one
half, measure recall on the other half, and average both directions. The threshold never sees the posts it is
evaluated on. Calibrating on the validation split does not transfer: it gives a test FPR of 0.81/0.87 because of
the HatEval validation–test shift.

**Why only 50 % of eligible words?**
That is our main intensity. The dose-response sweep shows the effect grows with ρ (Char LR / leet:
90.1 % → 50.3 % from ρ = 0.25 to 1.0).

**Why are benign posts also obfuscated?**
To measure FPR under attack: a real platform sees disguised benign text too (gaming slang, leetspeak usernames).

## Results and their interpretation

**Your TF-IDF models have 95 % recall. Isn't that great?**
No. They flag about 90 % of benign tweets (FPR 0.89/0.92), and their ROC-AUC on this test split is only
0.62/0.63, close to chance. High recall comes from over-flagging. That is why we no longer rank model families.

**Then why keep the TF-IDF models at all?**
They are the standard baselines (keyword-style moderation), and the effect of obfuscation on them is still
measurable at matched FPR (8–17 pp). They also show that character n-grams are *not* automatically robust,
which surprised us.

**Why was the character model hurt more than the word model by leetspeak?**
Leetspeak and swaps change several characters inside one word, which destroys most of the word's character
n-grams. Insertion adds one character and leaves most n-grams intact, so Char LR loses only about 5.6 pp there.

**Isn't the normalizer result circular?**
On our own attacks, yes. N exactly inverts them, so N(T(x)) = N(x), and we call that a sanity check only. That
is why we added held-out attacks (N recovers ≤ 0.8 pp) and NoisyHate. On real human perturbations, N recovers
3.4 of 5.2 pp (65 %) for RoBERTa.

**So does normalization work or not?**
It is a cheap complement (0.04 ms per post) that helps on real human text, but it only reverses the characters it
lists, it cannot fix swaps, and it pushes RoBERTa's clean FPR from 0.20 to 0.23, above our guardrail. Our
recommendation is to use it as a second view combined with the original score, or to train on perturbed text.

**Why does normalization increase RoBERTa's FPR?**
Our hypothesis is lower-casing: RoBERTa is cased, and capitals carry signal. The direct test is a case-preserving
r1. We ran it for the TF-IDF models; for RoBERTa it is future work.

**Which normalization rule matters most?**
On human text, r5 (repeated letters, "trashhhh") and r4 (digits as letters, "cl0wn"). r1 and r2 add nothing for
TF-IDF on NoisyHate, because the vectorizers already lower-case and NoisyHate has few homoglyphs.

**Your NoisyHate recall is only 10–21 %. How can you conclude anything?**
NoisyHate is toxicity, not hate, so absolute recall is low and we interpret only paired changes. We report b/c,
CIs and conditional recall. We also say openly that the RoBERTa H1 decision there is fragile: its CI contains
5 pp.

## Validity and limitations

**Why is there no ROC-AUC, held-out or ablation result for RoBERTa?**
The original run stored only RoBERTa's 0/1 decisions (seed 42, τ = 0.5), not its scores, and re-scoring it on our
CPU budget did not fit. Two points still hold. First, its τ = 0.5 already gives FPR 0.20, so it is at the matched
operating point. Second, the held-out result holds for any detector, because N leaves those characters unchanged.
`make experiments` fills the missing cells.

**Did RoBERTa see your test data?**
Possibly. Its model card lists HatEval among 13 training datasets. The authors' paper keeps the original HatEval
test split for testing, but the released checkpoint's data are undocumented. So we mark RoBERTa's TweetEval
results as in-distribution at best, and use NoisyHate, which is not in its training data, as the clean check.

**Why didn't you fine-tune RoBERTa yourselves?**
CPU-only budget. It is the first item for future work, together with adversarial training.

**Why did results differ between computers?**
Within one machine, reruns are bit-identical. Between arm64 and x86-64, TF-IDF recall differed by up to
1.0 pp: different numerical libraries give slightly different optimizer paths. All paper numbers come from one run.

**How can we reproduce your results?**
`make tables` regenerates every table, figure and number in the paper from the versioned per-post scores in
about 10 seconds. `make experiments` re-runs everything from scratch. There are 21 unit tests, and RoBERTa is
pinned to one Hub commit.

**Would results transfer to LLMs or other languages?**
We don't know. That is an explicit limitation. LLM moderators may read through simple obfuscation, but they are
much slower than our 1 ms (TF-IDF) and 63 ms (RoBERTa) per post.

## If you get a counter-argument

* Agree with what is true ("Yes, that is a limitation"), then give the evidence you have ("we checked X and found Y").
* Never defend an old claim we have withdrawn (the family ranking, synthetic restoration as a result).
* If you don't know: "We did not measure that. It would need [design], and we list it as future work."
