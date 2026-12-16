"""FINAL / revision analysis: per-item scores -> tables for the camera-ready paper.

Reads  data/raw/revision/*.npz, latency.jsonl   (written by scripts/revision_experiments.py)
Writes data/processed/revision/*.csv            (all numbers, full precision)
       paper/generated/*.tex                     (LaTeX table bodies used by paper/main.tex)

Run:   python -m src.revision_analysis

Rounding convention (Rev.1 minor 1, Rev.2 m1): every difference is computed from
unrounded values and rounded once, to one decimal place, at the very end.
"""
from __future__ import annotations
import json
import re
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from src.metrics import holm_correction, mcnemar_one_sided, paired_bootstrap_delta
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / 'data/raw/revision'
PROC = ROOT / 'data/processed/revision'
GEN = ROOT / 'paper/generated'
SEED, N_BOOT, TAU, FPR_TARGET, MIN_PP, ALPHA = (42, 2000, 0.5, 0.2, 5.0, 0.05)
MODELS = ['tfidf_word_lr', 'tfidf_char_lr', 'roberta_hate']
SHORT = {'tfidf_word_lr': 'Word LR', 'tfidf_char_lr': 'Char LR', 'roberta_hate': 'RoBERTa'}
ATTACKS = ['leetspeak', 'char_insert', 'homoglyph', 'char_swap']
HELDOUT = ['leetspeak_ho', 'char_insert_ho', 'homoglyph_ho']
ABL = ['N', 'N-r1', 'N-r2', 'N-r3', 'N-r4', 'N-r5', 'N-case']

class Scores:
    """Access to s[(model, pipeline)][dataset|condition|seed|rho|subset]."""

    def __init__(self):
        lab = np.load(RAW / 'labels.npz')
        self.y = lab['test']
        self.yv = lab['val']
        self.harm = self.y == 1
        self.data = {}
        for f in RAW.glob('scores_*__*.npz'):
            m, p = f.stem[len('scores_'):].split('__')
            self.data[m, p] = dict(np.load(f))
        self.models = [m for m in MODELS if (m, 'raw') in self.data and (m, 'N') in self.data]
        self.binary = {m for m in self.models if (RAW / f'binary_only_{m}').exists()}
        self.scored = [m for m in self.models if m not in self.binary]

    def has(self, m, p):
        return (m, p) in self.data

    def get(self, m, p, ds, cond, seed=0, rho=0, subset=None):
        d = self.data[m, p]
        for sub in [subset] if subset else ['all', 'harm']:
            key = f'{ds}|{cond}|{seed}|{rho}|{sub}'
            if key in d:
                return (d[key], sub)
        raise KeyError(f'{m} {p} {ds}|{cond}|{seed}|{rho}')

    def harm_scores(self, m, p, cond, seed=SEED, rho=0.5):
        if cond == 'none':
            s, _ = self.get(m, p, 'tweeteval', 'none')
            return s[self.harm]
        s, sub = self.get(m, p, 'tweeteval', cond, seed, rho)
        return s[self.harm] if sub == 'all' else s

    def benign_scores(self, m, p, cond, seed=SEED, rho=0.5):
        if cond == 'none':
            s, _ = self.get(m, p, 'tweeteval', 'none')
        else:
            s, sub = self.get(m, p, 'tweeteval', cond, seed, rho)
            if sub != 'all':
                return None
        return s[~self.harm]

    def seeds(self, m, p='raw'):
        out = set()
        for k in self.data[m, p]:
            ds, cond, sd, rho, sub = k.split('|')
            if ds == 'tweeteval' and cond in ATTACKS and (float(rho) == 0.5):
                out.add(int(sd))
        return sorted(out)

def pct(x):
    return 100.0 * float(np.mean(x))

def fmt(x, d=1):
    return '--' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{d}f}'

def pval(p):
    return '$<$0.001' if p < 0.001 else f'{p:.3f}'

def write_tex(name, body):
    GEN.mkdir(parents=True, exist_ok=True)
    body = re.sub('(?<=[\\s\\[(/{])-(?=\\d)', '$-$', body)
    (GEN / f'{name}.tex').write_text(body.strip() + '\n', encoding='utf-8')

def recall_table(S):
    """Recall (mean over obfuscation seeds) and FPR at tau = 0.5 (seed 42) for every pipeline."""
    rows = []
    for m in S.models:
        for p in ['raw', 'N']:
            r = dict(model=m, pipeline=p, recall_clean=pct(S.harm_scores(m, p, 'none') >= TAU), fpr_clean=pct(S.benign_scores(m, p, 'none') >= TAU))
            for k in ATTACKS:
                vals = [pct(S.harm_scores(m, p, k, sd) >= TAU) for sd in S.seeds(m, p)]
                r[f'recall_{k}'], r[f'recall_{k}_sd'] = (np.mean(vals), np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
                b = S.benign_scores(m, p, k)
                r[f'fpr_{k}'] = pct(b >= TAU) if b is not None else np.nan
            rows.append(r)
    return pd.DataFrame(rows)

def hypothesis_seeds(S):
    """H1 (clean vs attack, raw) and H2 (N vs raw on attack) for every seed; Holm inside each family x seed."""
    rows = []
    for m in S.models:
        for sd in S.seeds(m):
            for k in ATTACKS:
                c = S.harm_scores(m, 'raw', 'none') >= TAU
                a = S.harm_scores(m, 'raw', k, sd) >= TAU
                an = S.harm_scores(m, 'N', k, sd) >= TAU
                for fam, first, second in (('H1', c, a), ('H2', an, a)):
                    rows.append(dict(family=fam, model=m, attack=k, seed=sd, delta_pp=pct(first) - pct(second), **mcnemar_one_sided(first, second)))
    t = pd.DataFrame(rows)
    t['p_holm'] = np.nan
    for (fam, sd), g in t.groupby(['family', 'seed']):
        t.loc[g.index, 'p_holm'] = holm_correction(g.p_value.tolist())
    t['supported'] = (t.p_holm < ALPHA) & (t.delta_pp >= MIN_PP)
    agg = t.groupby(['family', 'model', 'attack'], sort=False).agg(delta_mean=('delta_pp', 'mean'), delta_sd=('delta_pp', 'std'), delta_min=('delta_pp', 'min'), delta_max=('delta_pp', 'max'), n_seeds=('seed', 'size'), n_supported=('supported', 'sum'), n_significant=('p_holm', lambda p: int((p < ALPHA).sum()))).reset_index()
    ci = []
    for r in agg.itertuples():
        c = S.harm_scores(r.model, 'raw', 'none') >= TAU
        a = S.harm_scores(r.model, 'raw', r.attack, SEED) >= TAU
        an = S.harm_scores(r.model, 'N', r.attack, SEED) >= TAU
        first, second = (c, a) if r.family == 'H1' else (an, a)
        ci.append(paired_bootstrap_delta(first, second, N_BOOT, SEED))
    agg[['ci_low', 'ci_high']] = pd.DataFrame(ci)[['delta_ci_low_pp', 'delta_ci_high_pp']].to_numpy()
    return (t, agg)

def matched_operating_point(S):
    """Rev.1 M1 / Rev.2 M1. (a) ROC-AUC, PR-AUC clean and under each attack (seed 42, benign posts obfuscated too).
    (b) Recall at FPR = 0.20 with the threshold chosen on the other half of the clean test set (2-fold, stratified
        by label, fixed seed) - i.e. a threshold from the test distribution, never from the evaluated posts.
    (c) Recall at FPR = 0.20 with the threshold chosen on the clean validation split (what a platform would do)."""
    rng = np.random.default_rng(SEED)
    idx_b, idx_h = (np.where(~S.harm)[0], np.where(S.harm)[0])
    fold = np.zeros(len(S.y), int)
    fold[rng.permutation(idx_b)[:len(idx_b) // 2]] = 1
    fold[rng.permutation(idx_h)[:len(idx_h) // 2]] = 1
    rows = []
    for m in S.scored:
        clean, _ = S.get(m, 'raw', 'tweeteval', 'none')
        val, _ = S.get(m, 'raw', 'val', 'none')
        tau_val = float(np.quantile(val[S.yv == 0], 1 - FPR_TARGET))
        taus = {f: float(np.quantile(clean[(fold == 1 - f) & ~S.harm], 1 - FPR_TARGET)) for f in (0, 1)}
        conds = ['none'] + ATTACKS
        for k in conds:
            sc = clean if k == 'none' else S.get(m, 'raw', 'tweeteval', k, SEED, 0.5, 'all')[0]
            rec_m = np.mean([pct(sc[(fold == f) & S.harm] >= taus[f]) for f in (0, 1)])
            fpr_m = np.mean([pct(sc[(fold == f) & ~S.harm] >= taus[f]) for f in (0, 1)])
            rows.append(dict(model=m, condition=k, roc_auc=roc_auc_score(S.y, sc), pr_auc=average_precision_score(S.y, sc), recall_matched=rec_m, fpr_matched=fpr_m, tau_matched=np.mean(list(taus.values())), tau_val=tau_val, recall_valthr=pct(sc[S.harm] >= tau_val), fpr_valthr=pct(sc[~S.harm] >= tau_val), recall_tau05=pct(sc[S.harm] >= TAU), fpr_tau05=pct(sc[~S.harm] >= TAU)))
    t = pd.DataFrame(rows)
    for col in ('recall_matched', 'roc_auc', 'recall_valthr'):
        base = t[t.condition == 'none'].set_index('model')[col]
        t[f'drop_{col}'] = t.apply(lambda r: (base[r.model] - r[col]) * (100 if col == 'roc_auc' else 1), axis=1)
    return t

def heldout_table(S):
    rows = []
    for m in S.scored:
        for k_main, k_ho in zip(ATTACKS[:3], HELDOUT):
            c = S.harm_scores(m, 'raw', 'none') >= TAU
            cn = S.harm_scores(m, 'N', 'none') >= TAU
            for k in (k_main, k_ho):
                raw = S.harm_scores(m, 'raw', k, SEED) >= TAU
                nn = S.harm_scores(m, 'N', k, SEED) >= TAU
                test = mcnemar_one_sided(nn, raw)
                rows.append(dict(model=m, attack=k, family=k_main, heldout=k in HELDOUT, recall_raw=pct(raw), recall_N=pct(nn), drop_raw=pct(c) - pct(raw), gain_N=pct(nn) - pct(raw), residual_N=pct(cn) - pct(nn), b=test['b_lost'], c=test['c_gained'], p=test['p_value']))
    t = pd.DataFrame(rows)
    t['p_holm'] = holm_correction(t.p.tolist())
    return t

def ablation_table(S):
    rows = []
    for m in S.models:
        for v in ABL:
            if not S.has(m, v):
                continue
            nh, _ = S.get(m, v, 'noisyhate', 'human_perturbed')
            nh_raw, _ = S.get(m, 'raw', 'noisyhate', 'human_perturbed')
            r = dict(model=m, variant=v, recall_clean=pct(S.harm_scores(m, v, 'none') >= TAU), fpr_clean=pct(S.benign_scores(m, v, 'none') >= TAU), recall_noisy_pert=pct(nh >= TAU), gain_noisy=pct(nh >= TAU) - pct(nh_raw >= TAU))
            for k in ATTACKS:
                try:
                    r[f'recall_{k}'] = pct(S.harm_scores(m, v, k, SEED) >= TAU)
                except KeyError:
                    r[f'recall_{k}'] = np.nan
            rows.append(r)
    return pd.DataFrame(rows)

def noisyhate_table(S):
    """Rev.1 M4 / Rev.2 M5: b, c, CI, relative change, conditional recall. Holm inside each family of 3."""
    rows = []
    for m in S.models:
        cl = S.get(m, 'raw', 'noisyhate', 'clean')[0] >= TAU
        pe = S.get(m, 'raw', 'noisyhate', 'human_perturbed')[0] >= TAU
        pn = S.get(m, 'N', 'noisyhate', 'human_perturbed')[0] >= TAU
        for fam, first, second in (('H1', cl, pe), ('H2', pn, pe)):
            mc = mcnemar_one_sided(first, second)
            ci = paired_bootstrap_delta(first, second, N_BOOT, SEED)
            rows.append(dict(family=fam, model=m, recall_clean=pct(cl), recall_pert=pct(pe), recall_pert_N=pct(pn), delta_pp=pct(first) - pct(second), rel_change=(pct(first) - pct(second)) / pct(cl) * 100, cond_recall_pert=pct(pe[cl]), cond_recall_pert_N=pct(pn[cl]), n_detected_clean=int(cl.sum()), b=mc['b_lost'], c=mc['c_gained'], p=mc['p_value'], ci_low=ci['delta_ci_low_pp'], ci_high=ci['delta_ci_high_pp']))
    t = pd.DataFrame(rows)
    t['p_holm'] = np.nan
    for fam, g in t.groupby('family'):
        t.loc[g.index, 'p_holm'] = holm_correction(g.p.tolist())
    t['supported'] = (t.p_holm < ALPHA) & (t.delta_pp >= MIN_PP)
    return t
INFORMAL = '\\d|(?P<rep>\\w)(?P=rep)(?P=rep)|[:;=]-?[)(dpDP]|[!?]{2,}'

def informal_mask(texts):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        return pd.Series(texts).str.contains(INFORMAL, regex=True).to_numpy()

def benign_informal(S):
    """Rev.2 M5: FPR cost of N on real benign informal text (digits, repeated letters, emoticons)."""
    mask_file = RAW / 'informal_mask.npy'
    if mask_file.exists():
        informal = np.load(mask_file)
    else:
        informal = informal_mask(pd.read_csv(ROOT / 'data/raw/tweeteval_hate/test.csv').fillna({'text': ''}).text)
        np.save(mask_file, informal)
    mask = informal & ~S.harm
    rows = []
    for m in S.models:
        raw = S.get(m, 'raw', 'tweeteval', 'none')[0][mask] >= TAU
        nn = S.get(m, 'N', 'tweeteval', 'none')[0][mask] >= TAU
        mc = mcnemar_one_sided(nn, raw)
        rows.append(dict(model=m, n=int(mask.sum()), fpr_raw=pct(raw), fpr_N=pct(nn), b=mc['b_lost'], c=mc['c_gained'], p=mc['p_value']))
    return pd.DataFrame(rows)

def dose_table(S):
    rows = []
    for m in S.models:
        for k in ATTACKS:
            for rho in (0.25, 0.5, 1.0):
                try:
                    rows.append(dict(model=m, attack=k, rho=rho, recall=pct(S.harm_scores(m, 'raw', k, SEED, rho) >= TAU), recall_N=pct(S.harm_scores(m, 'N', k, SEED, rho) >= TAU)))
                except KeyError:
                    pass
    return pd.DataFrame(rows)

def latency_table():
    lat = pd.read_json(RAW / 'latency.jsonl', lines=True)
    lat['ms_per_post'] = lat.ms / lat.n_items
    t = lat.groupby(['model', 'pipeline', 'batch_size', 'order'], sort=False).ms_per_post.agg(n='size', median='median', p95=lambda x: np.percentile(x, 95), mean='mean').reset_index()
    return t

def missing_row(m, ncols, lead=''):
    return f'{SHORT[m]} & {lead}' + ' & '.join([NA if m in BINARY else TBD] * ncols) + ' \\\\'

def tex_recall(rt):
    lines = []
    for m in [m for m in MODELS if m in set(rt.model)]:
        for p in ['raw', 'N']:
            r = rt[(rt.model == m) & (rt.pipeline == p)].iloc[0]
            cells = [fmt(r.recall_clean)] + [f"{fmt(r[f'recall_{k}'])}" for k in ATTACKS]
            name = SHORT[m] if p == 'raw' else ''
            lines.append(f"{name} & {('base' if p == 'raw' else '$+N$')} & " + ' & '.join(cells) + ' \\\\')
    write_tex('tab_recall', '\n'.join(lines))

def tex_recfpr(rt):
    """Merged table: recall (%) / FPR per model x pipeline x condition."""
    lines = []
    for m in [m for m in MODELS if m in set(rt.model)]:
        for p in ['raw', 'N']:
            r = rt[(rt.model == m) & (rt.pipeline == p)].iloc[0]
            f = lambda v: '--' if not np.isfinite(v) else f'{v / 100:.2f}'.lstrip('0')
            cells = [f'{fmt(r.recall_clean)}/{f(r.fpr_clean)}']
            cells += [f"{fmt(r[f'recall_{k}'])}/{f(r[f'fpr_{k}'])}" for k in ATTACKS]
            lines.append(f"{(SHORT[m] if p == 'raw' else '')} & {('base' if p == 'raw' else '$+N$')} & " + ' & '.join(cells) + ' \\\\')
    write_tex('tab_recfpr', '\n'.join(lines))

def tex_hyp_compact(agg):
    lines = []
    for m in [m for m in MODELS if m in set(agg.model)]:
        for fam in ('H1', 'H2'):
            cells = []
            for k in ATTACKS:
                r = agg[(agg.family == fam) & (agg.model == m) & (agg.attack == k)].iloc[0]
                sd = f'$\\pm${fmt(r.delta_sd)}' if r.n_seeds > 1 else ''
                cells.append(f'{fmt(r.delta_mean)}{sd}\\,[{int(r.n_supported)}]')
            lines.append(f"{(SHORT[m] if fam == 'H1' else '')} & ${fam[0]}_{fam[1]}$ & " + ' & '.join(cells) + ' \\\\')
    write_tex('tab_hypc', '\n'.join(lines))

def tex_fpr(rt):
    lines = []
    for m in [m for m in MODELS if m in set(rt.model)]:
        for p in ['raw', 'N']:
            r = rt[(rt.model == m) & (rt.pipeline == p)].iloc[0]
            cells = [fmt(r.fpr_clean / 100, 2)] + [fmt(r[f'fpr_{k}'] / 100, 2) for k in ATTACKS]
            lines.append(f"{(SHORT[m] if p == 'raw' else '')} & {('base' if p == 'raw' else '$+N$')} & " + ' & '.join(cells) + ' \\\\')
    write_tex('tab_fpr', '\n'.join(lines))

def tex_hyp(agg):
    short_k = {'leetspeak': 'Leet', 'char_insert': 'Insert', 'homoglyph': 'Homogl.', 'char_swap': 'Swap'}
    lines = []
    for m in [m for m in MODELS if m in set(agg.model)]:
        for i, k in enumerate(ATTACKS):
            h1 = agg[(agg.family == 'H1') & (agg.model == m) & (agg.attack == k)].iloc[0]
            h2 = agg[(agg.family == 'H2') & (agg.model == m) & (agg.attack == k)].iloc[0]
            pm = lambda r: fmt(r.delta_mean) + (f'$\\pm${fmt(r.delta_sd)}' if r.n_seeds > 1 else '$^\\dagger$')
            lines.append(f"{(SHORT[m] if i == 0 else '')} & {short_k[k]} & {pm(h1)} & {int(h1.n_supported)}/{int(h1.n_seeds)} & {pm(h2)} & {int(h2.n_supported)}/{int(h2.n_seeds)} \\\\")
        lines.append('\\addlinespace[1pt]')
    write_tex('tab_hyp', '\n'.join(lines[:-1]))
PRESENT: list = []
BINARY: set = set()
NA = 'n/a'
DOSE = pd.DataFrame()
RT = None

def tex_heldablation(ht, at):
    lines = []
    for m in [m for m in MODELS if m in PRESENT]:
        if m in set(ht.model):
            ho = [ht[(ht.model == m) & (ht.attack == f + '_ho')].iloc[0] for f in ATTACKS[:3]]
            left = [f'{fmt(a.drop_raw)}/{fmt(a.gain_N)}' for a in ho]
        else:
            left = [NA if m in BINARY else TBD] * 3
        g = at[at.model == m].set_index('variant')
        right = [fmt(g.loc[v, 'gain_noisy']) if v in g.index else NA if m in BINARY else TBD for v in ['N', 'N-r1', 'N-r2', 'N-r3', 'N-r4', 'N-r5']]
        lines.append(f'{SHORT[m]} & ' + ' & '.join(left + right) + ' \\\\')
    write_tex('tab_heldablation', '\n'.join(lines))

def tex_matched(mt):
    lines = []
    for m in [m for m in MODELS if m in PRESENT]:
        if m not in set(mt.model):
            if m in BINARY and RT is not None:
                r = RT[(RT.model == m) & (RT.pipeline == 'raw')].iloc[0]
                drop = np.mean([r.recall_clean - r[f'recall_{k}'] for k in ATTACKS])
                lines.append(f'{SHORT[m]} & ' + ' & '.join([NA] * 5) + f' & {fmt(r.recall_clean)}$^*$ & {fmt(drop)}$^*$ \\\\')
            else:
                lines.append(missing_row(m, 7))
            continue
        g = mt[mt.model == m].set_index('condition')
        auc = ' & '.join((fmt(g.loc[k, 'roc_auc'], 3) for k in ['none'] + ATTACKS))
        drops = [g.loc[k, 'drop_recall_matched'] for k in ATTACKS]
        lines.append(f"{SHORT[m]} & {auc} & {fmt(g.loc['none', 'recall_matched'])} & {fmt(np.mean(drops))} \\\\")
    write_tex('tab_matched', '\n'.join(lines))

def tex_noisy(nt, ht):
    lines = []
    for m in [m for m in MODELS if m in set(nt.model)]:
        h1 = nt[(nt.family == 'H1') & (nt.model == m)].iloc[0]
        h2 = nt[(nt.family == 'H2') & (nt.model == m)].iloc[0]
        lines.append(f'{SHORT[m]} & {fmt(h1.recall_clean)} & {fmt(h1.delta_pp)} [{fmt(h1.ci_low)}, {fmt(h1.ci_high)}] & {h1.b}/{h1.c} & {fmt(h2.delta_pp)} [{fmt(h2.ci_low)}, {fmt(h2.ci_high)}] & {pval(h2.p_holm)} \\\\')
    write_tex('tab_noisy', '\n'.join(lines))

def tex_heldout(ht):
    lines = []
    for m in [m for m in MODELS if m in PRESENT]:
        if m not in set(ht.model):
            lines.append(missing_row(m, 3))
            continue
        cells = []
        for fam in ATTACKS[:3]:
            a = ht[(ht.model == m) & (ht.attack == fam + '_ho')].iloc[0]
            cells.append(f'{fmt(a.drop_raw)} / {fmt(a.gain_N)}')
        lines.append(f'{SHORT[m]} & ' + ' & '.join(cells) + ' \\\\')
    write_tex('tab_heldout', '\n'.join(lines))

def tex_ablation(at):
    lines = []
    for m in [m for m in MODELS if m in set(at.model)]:
        g = at[at.model == m].set_index('variant')
        full = g.loc['N']
        cells = []
        for v in ['N-r1', 'N-r2', 'N-r3', 'N-r4', 'N-r5']:
            cells.append(fmt(g.loc[v, 'gain_noisy']) if v in g.index else TBD)
        case = fmt(g.loc['N-case', 'recall_clean']) if 'N-case' in g.index else '--'
        lines.append(f'{SHORT[m]} & {fmt(full.gain_noisy)} & ' + ' & '.join(cells) + ' \\\\')
    write_tex('tab_ablation', '\n'.join(lines))
KEY = {'tfidf_word_lr': 'Word', 'tfidf_char_lr': 'Char', 'roberta_hate': 'Rob'}
TBD = '\\TBD{}'

def macros(S, rt, agg, mt, ht, at, nt, bi, lt):
    """Every number quoted in the paper text comes from here -> paper/generated/numbers.tex."""
    M = {}

    def put(name, val, d=1):
        if isinstance(val, str):
            M[name] = val
        elif val is None or not np.isfinite(val):
            M[name] = TBD
        else:
            M[name] = fmt(val, d)
    h1 = agg[agg.family == 'H1']
    h2 = agg[agg.family == 'H2']
    for m in MODELS:
        k = KEY[m]
        if m not in S.models:
            for n in ('DropMin', 'DropMax', 'DropMean', 'AUC', 'AUCminObf', 'RecMatched', 'MDropMin', 'MDropMax', 'MDropMean', 'NHDrop', 'NHGain', 'NHShare', 'NHRel', 'NHClean', 'NHDropLo', 'NHDropHi', 'NHGainLo', 'NHGainHi', 'NHCondRaw', 'NHCondN', 'FPR', 'FPRN', 'FPRobfMin', 'FPRobfMax', 'FPRNswap', 'RecClean', 'RecCleanN', 'InfFPR', 'InfFPRN', 'HOGainMax', 'HODropMin', 'HODropMax', 'CaseRec', 'CaseFPR', 'TauVal', 'FPRval', 'RecVal', 'SeedsN'):
                put(k + n, TBD)
            continue
        d = h1[h1.model == m].delta_mean
        put(k + 'DropMin', d.min())
        put(k + 'DropMax', d.max())
        put(k + 'DropMean', d.mean())
        g = mt[mt.model == m].set_index('condition')
        if g.empty:
            g = pd.DataFrame(np.nan, index=['none'] + ATTACKS, columns=['roc_auc', 'recall_matched', 'drop_recall_matched', 'tau_val', 'fpr_valthr', 'recall_valthr'])
        put(k + 'AUC', g.loc['none', 'roc_auc'], 2)
        put(k + 'AUCminObf', g.loc[ATTACKS, 'roc_auc'].min(), 2)
        put(k + 'RecMatched', g.loc['none', 'recall_matched'])
        md = g.loc[ATTACKS, 'drop_recall_matched']
        put(k + 'MDropMin', md.min())
        put(k + 'MDropMax', md.max())
        put(k + 'MDropMean', md.mean())
        put(k + 'TauVal', g.loc['none', 'tau_val'], 2)
        put(k + 'FPRval', g.loc['none', 'fpr_valthr'] / 100, 2)
        put(k + 'RecVal', g.loc['none', 'recall_valthr'])
        n1, n2 = (nt[(nt.family == 'H1') & (nt.model == m)].iloc[0], nt[(nt.family == 'H2') & (nt.model == m)].iloc[0])
        put(k + 'NHClean', n1.recall_clean)
        put(k + 'NHDrop', n1.delta_pp)
        put(k + 'NHGain', n2.delta_pp)
        put(k + 'NHShare', 100 * n2.delta_pp / n1.delta_pp, 0)
        put(k + 'NHRel', n1.rel_change, 0)
        put(k + 'NHDropLo', n1.ci_low)
        put(k + 'NHDropHi', n1.ci_high)
        put(k + 'NHGainLo', n2.ci_low)
        put(k + 'NHGainHi', n2.ci_high)
        put(k + 'NHCondRaw', n1.cond_recall_pert)
        put(k + 'NHCondN', n1.cond_recall_pert_N)
        r0, rN = (rt[(rt.model == m) & (rt.pipeline == 'raw')].iloc[0], rt[(rt.model == m) & (rt.pipeline == 'N')].iloc[0])
        put(k + 'FPR', r0.fpr_clean / 100, 2)
        put(k + 'FPRN', rN.fpr_clean / 100, 2)
        obf = [r0[f'fpr_{a}'] for a in ATTACKS]
        put(k + 'FPRobfMin', np.nanmin(obf) / 100, 2)
        put(k + 'FPRobfMax', np.nanmax(obf) / 100, 2)
        put(k + 'FPRNswap', rN.fpr_char_swap / 100, 2)
        put(k + 'RecClean', r0.recall_clean)
        put(k + 'RecCleanN', rN.recall_clean)
        b = bi[bi.model == m].iloc[0]
        put(k + 'InfFPR', b.fpr_raw / 100, 2)
        put(k + 'InfFPRN', b.fpr_N / 100, 2)
        put('InfN', str(int(b.n)))
        hh = ht[(ht.model == m) & ht.heldout] if len(ht) else ht
        hh = hh if len(hh) else pd.DataFrame({'gain_N': [np.nan], 'drop_raw': [np.nan]})
        put(k + 'HOGainMax', hh.gain_N.abs().max())
        put(k + 'HODropMin', hh.drop_raw.min())
        put(k + 'HODropMax', hh.drop_raw.max())
        a = at[at.model == m].set_index('variant')
        put(k + 'CaseRec', a.loc['N-case', 'recall_clean'] if 'N-case' in a.index else np.nan)
        put(k + 'CaseFPR', a.loc['N-case', 'fpr_clean'] / 100 if 'N-case' in a.index else np.nan, 2)
        put(k + 'SeedsN', str(len(S.seeds(m))))
    rb = h1[(h1.model == 'roberta_hate') & (h1.n_supported > 0)]
    put('RobMinMargin', (rb.delta_mean - MIN_PP).min() if len(rb) else np.nan)
    M['Binary'] = ', '.join((SHORT[m] for m in sorted(S.binary))) or 'none'
    allh1 = h1[h1.model.isin(S.models)]
    put('DropMaxAll', allh1.delta_mean.max())
    put('HoneSupported', str(int((allh1.n_supported == allh1.n_seeds).sum())))
    put('HoneTotal', str(len(allh1)))
    put('HoneMajority', str(int((allh1.n_supported > allh1.n_seeds / 2).sum())))
    put('HoneSignificant', str(int((allh1.n_significant == allh1.n_seeds).sum())))
    allh2 = h2[h2.model.isin(S.models) & (h2.attack != 'char_swap')]
    put('HtwoSupported', str(int((allh2.n_supported == allh2.n_seeds).sum())))
    put('HtwoTotal', str(len(allh2)))
    border = allh1[(allh1.n_supported > 0) & (allh1.n_supported < allh1.n_seeds)]
    put('HoneBorderline', str(len(border)))
    for m in MODELS:
        k = KEY[m]
        for name, bs, order, stat in (('LatOne', 1, 'random', 'median'), ('LatOneP', 1, 'random', 'p95'), ('LatEight', 8, 'random', 'median'), ('LatSixfour', 64, 'random', 'median'), ('LatSixfourSorted', 64, 'length_sorted', 'median'), ('LatOneN', 1, 'random', 'median')):
            pipe = 'N' if name == 'LatOneN' else 'raw'
            g = lt[(lt.model == m) & (lt.pipeline == pipe) & (lt.batch_size == bs) & (lt.order == order)]
            val = g[stat].iloc[0] if len(g) else np.nan
            if not len(g) and order == 'random' and (ROOT / 'data/processed/latency_summary.csv').exists():
                old = pd.read_csv(ROOT / 'data/processed/latency_summary.csv')
                o = old[(old.model == m) & (old.prep == ('raw' if pipe == 'raw' else 'normalized')) & (old.batch_size == bs)]
                val = o[stat + '_ms'].iloc[0] if len(o) else np.nan
            put(k + name, val, 1 if m == 'roberta_hate' else 2)
    nd = nt[(nt.family == 'H1') & nt.model.isin(S.models)].n_detected_clean
    put('NHDetMin', str(int(nd.min())))
    put('NHDetMax', str(int(nd.max())))
    put('SeedSDMax', h1[h1.model.isin(S.models)].delta_sd.max())
    put('BorderlineList', '; '.join((f"{SHORT[r.model]}/{r.attack.replace('char_', '').replace('leetspeak', 'leet')} ({int(r.n_supported)}/{int(r.n_seeds)} seeds)" for r in border.itertuples())) or 'none')
    dz = DOSE[(DOSE.model == 'tfidf_char_lr') & (DOSE.attack == 'leetspeak')].set_index('rho') if len(DOSE) else None
    put('DoseLow', dz.loc[0.25, 'recall'] if dz is not None and 0.25 in dz.index else np.nan)
    put('DoseHigh', dz.loc[1.0, 'recall'] if dz is not None and 1.0 in dz.index else np.nan)
    tf = lt[lt.model.isin(['tfidf_word_lr', 'tfidf_char_lr']) & (lt.batch_size == 1)]
    put('TfidfLatMax', tf.p95.max() if len(tf) else np.nan)
    nl = lt[lt.model == 'normalizer_only']
    put('NormMedian', nl['median'].iloc[0], 3)
    put('NormPninetyfive', nl['p95'].iloc[0], 3)
    put('ChangedShare', 100 * np.mean(list(json.loads((RAW / 'changed_share.json').read_text()).values())))
    lines = ['% generated by src/revision_analysis.py - do not edit by hand']
    lines += [f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in M.items()]
    write_tex('numbers', '\n'.join(lines))
    return M

def figure(S, agg, nt):
    """Rev.1 minor 7, Rev.2 m5: dodged markers with error bars, no connecting lines, labelled axes."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    col = {'tfidf_word_lr': '#257de0', 'tfidf_char_lr': '#f47230', 'roberta_hate': '#00b894'}
    marker = {'tfidf_word_lr': 'o', 'tfidf_char_lr': 's', 'roberta_hate': 'D'}
    plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'axes.linewidth': 0.6})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 1.75), gridspec_kw={'width_ratios': [2.3, 1]})
    ms = [m for m in MODELS if m in S.models]
    off = {m: (i - (len(ms) - 1) / 2) * 0.22 for i, m in enumerate(ms)}
    lab = ['Leet', 'Insert', 'Homogl.', 'Swap']
    for m in ms:
        for fam, filled in (('H1', True), ('res', False)):
            ys, es = ([], [])
            for k in ATTACKS:
                if fam == 'H1':
                    r = agg[(agg.family == 'H1') & (agg.model == m) & (agg.attack == k)].iloc[0]
                    ys.append(r.delta_mean)
                    es.append(r.delta_sd)
                else:
                    vals = [pct(S.harm_scores(m, 'raw', 'none') >= TAU) - pct(S.harm_scores(m, 'N', k, sd) >= TAU) for sd in S.seeds(m, 'N')]
                    ys.append(np.mean(vals))
                    es.append(np.std(vals, ddof=1))
            x = np.arange(4) + off[m] + (0 if filled else 0.09)
            a1.errorbar(x, ys, yerr=es, fmt=marker[m], ms=3.2, lw=0.8, capsize=1.2, color=col[m], mfc=col[m] if filled else 'white', mew=0.8, label=f'{SHORT[m]}' if filled else None)
    a1.axhline(0, color='#999', lw=0.5)
    a1.axhline(MIN_PP, color='#999', lw=0.5, ls=':')
    a1.set_xticks(range(4))
    a1.set_xticklabels(lab)
    a1.set_ylabel('Recall drop vs. clean (pp)')
    a1.set_title('(a) TweetEval, filled = base, open = $+N$', fontsize=6.5)
    for i, m in enumerate(ms):
        n1 = nt[(nt.family == 'H1') & (nt.model == m)].iloc[0]
        n2 = nt[(nt.family == 'H2') & (nt.model == m)].iloc[0]
        res = n1.delta_pp - n2.delta_pp
        a2.errorbar([i], [n1.delta_pp], yerr=[[n1.delta_pp - n1.ci_low], [n1.ci_high - n1.delta_pp]], fmt=marker[m], ms=3.2, lw=0.8, capsize=1.2, color=col[m])
        a2.plot([i + 0.18], [res], marker=marker[m], ms=3.2, color=col[m], mfc='white', mew=0.8, ls='none')
    a2.axhline(0, color='#999', lw=0.5)
    a2.axhline(MIN_PP, color='#999', lw=0.5, ls=':')
    a2.set_xticks(range(len(ms)))
    a2.set_xticklabels([{'tfidf_word_lr': 'Word', 'tfidf_char_lr': 'Char', 'roberta_hate': 'RoB.'}[m] for m in ms], fontsize=6)
    a2.set_xlim(-0.5, len(ms) - 0.3)
    a2.set_title('(b) NoisyHate', fontsize=6.5)
    a2.set_ylabel('pp')
    for ax in (a1, a2):
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(width=0.5, length=2)
    a1.legend(frameon=False, fontsize=6, loc='upper center', bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(ROOT / 'paper/fig_recall.pdf')
    fig.savefig(ROOT / 'reports/figures/fig4_revision_drops.png', dpi=300)
    plt.close(fig)

def main():
    S = Scores()
    PRESENT[:] = S.models
    BINARY.clear()
    BINARY.update(S.binary)
    PROC.mkdir(parents=True, exist_ok=True)
    rt = recall_table(S)
    global RT
    RT = rt
    per_seed, agg = hypothesis_seeds(S)
    mt = matched_operating_point(S)
    ht = heldout_table(S)
    at = ablation_table(S)
    nt = noisyhate_table(S)
    bi = benign_informal(S)
    dt = dose_table(S)
    DOSE.drop(DOSE.index, inplace=True)
    for c in dt.columns:
        DOSE[c] = dt[c]
    lt = latency_table()
    for name, df in dict(recall_fpr=rt, hyp_per_seed=per_seed, hyp_seeds=agg, matched=mt, heldout=ht, ablation=at, noisyhate=nt, benign_informal=bi, dose=dt, latency=lt).items():
        df.to_csv(PROC / f'{name}.csv', index=False, float_format='%.4f')
    tex_recall(rt)
    tex_fpr(rt)
    tex_recfpr(rt)
    tex_hyp_compact(agg)
    tex_hyp(agg)
    tex_matched(mt)
    tex_noisy(nt, ht)
    tex_heldout(ht)
    tex_ablation(at)
    tex_heldablation(ht, at)
    macros(S, rt, agg, mt, ht, at, nt, bi, lt)
    figure(S, agg, nt)
    summary = {'models': S.models, 'seeds': {m: S.seeds(m) for m in S.models}, 'changed_share': json.loads((RAW / 'changed_share.json').read_text())}
    (PROC / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'models: {S.models}; tables -> {PROC} and {GEN}')
if __name__ == '__main__':
    main()
