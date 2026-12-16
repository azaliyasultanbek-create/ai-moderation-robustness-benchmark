"""FINAL / revision run (answers to the peer reviews of Task 4).

Unlike Task 3 (which logged only 0/1 decisions), this script stores the raw score
P(harmful) of every post, so all threshold-free and matched-operating-point metrics
can be computed afterwards without re-running the models (src/revision_analysis.py).

Per model and per pipeline it scores:
  * TweetEval test (clean), TweetEval validation (clean), NoisyHate clean / human-perturbed
  * the 4 main obfuscations with several obfuscation seeds          (Rev.1 M3, Rev.2 M3)
  * 3 held-out obfuscations built from characters N does not know   (Rev.2 M2b)
  * a dose-response sweep rho in {0.25, 1.0}                         (Rev.1 M3)
  * leave-one-out normalizer ablations N-r1..N-r5 and case-preserving N-case (Rev.2 M2c, M4)
  * latency of N alone and of each model on 1,000 posts              (Rev.2 M6)

Output: data/raw/revision/scores_<model>__<pipeline>.npz  (one file per model x pipeline,
        existing files are skipped, so an interrupted run can be resumed)
        data/raw/revision/latency.jsonl, data/raw/revision/meta_<model>.json

Usage:
  python scripts/revision_experiments.py                     # all models in configs/task3.yaml
  python scripts/revision_experiments.py --models tfidf_word_lr tfidf_char_lr
  python scripts/revision_experiments.py --models roberta_hate   # ~75 min on an 8-core laptop CPU
  python scripts/revision_experiments.py --fresh   # everything from scratch on ONE machine (camera-ready)
"""
from __future__ import annotations
import argparse
import json
import logging
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import yaml
from src.benchmark import environment_info
from src.models import build_detector
from src.normalize import make_normalizer
from src.perturbations import HELDOUT_TYPES, MAIN_TYPES, perturb_many
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger('revision')
OUT = ROOT / 'data/raw/revision'
MAIN_PIPELINES = ['raw', 'N']
ABLATIONS = ['N-r1', 'N-r2', 'N-r3', 'N-r4', 'N-r5', 'N-case']

def prep_fn(pipeline):
    return (lambda t: t) if pipeline == 'raw' else make_normalizer(pipeline)

def read(path):
    return pd.read_csv(ROOT / path).fillna({'text': ''})

def score(det, texts, prep, batch=32):
    out = np.empty(len(texts), dtype=np.float32)
    for s in range(0, len(texts), batch):
        out[s:s + batch] = det.predict_proba([prep(t) for t in texts[s:s + batch]])
    return out

def build_jobs(test, val, nh, cfg, pipeline, heavy):
    """Return {key: list_of_texts}. Keys: dataset|condition|seed|rho|subset.
    subset = 'all' (harmful + benign posts of the split) or 'harm' (harmful posts only).
    `heavy` = the model is slow (transformer): extra seeds / held-out use harmful posts only."""
    p = cfg['perturbations']
    rho0, mwl = (p['word_rate'], p['min_word_length'])
    rev = cfg.get('revision', {})
    seeds = rev.get('seeds_heavy' if heavy else 'seeds_light', [42])
    base_seed = cfg['experiment']['seed']
    harm = test[test.label == 1]
    T, I = (test.text.tolist(), test.id.astype(str).tolist())
    Th, Ih = (harm.text.tolist(), harm.id.astype(str).tolist())
    jobs = {}
    is_ablation = pipeline in ABLATIONS
    jobs['tweeteval|none|0|0|all'] = T
    jobs['noisyhate|human_perturbed|0|0|all'] = nh.perturbed_version.tolist()
    if not is_ablation:
        jobs['val|none|0|0|all'] = val.text.tolist()
        jobs['noisyhate|clean|0|0|all'] = nh.clean_version.tolist()
    if is_ablation and heavy:
        return jobs
    for k in MAIN_TYPES:
        jobs[f'tweeteval|{k}|{base_seed}|{rho0}|all'] = perturb_many(T, I, k, rho0, mwl, base_seed)[0]
    if is_ablation:
        return jobs
    for sd in seeds:
        if sd == base_seed:
            continue
        for k in MAIN_TYPES:
            if heavy:
                jobs[f'tweeteval|{k}|{sd}|{rho0}|harm'] = perturb_many(Th, Ih, k, rho0, mwl, sd)[0]
            else:
                jobs[f'tweeteval|{k}|{sd}|{rho0}|all'] = perturb_many(T, I, k, rho0, mwl, sd)[0]
    for k in HELDOUT_TYPES:
        if heavy:
            jobs[f'tweeteval|{k}|{base_seed}|{rho0}|harm'] = perturb_many(Th, Ih, k, rho0, mwl, base_seed)[0]
        else:
            jobs[f'tweeteval|{k}|{base_seed}|{rho0}|all'] = perturb_many(T, I, k, rho0, mwl, base_seed)[0]
    if not heavy:
        for rho in rev.get('dose_rates', []):
            for k in MAIN_TYPES:
                jobs[f'tweeteval|{k}|{base_seed}|{rho}|all'] = perturb_many(T, I, k, rho, mwl, base_seed)[0]
    return jobs

def latency_runs(det, name, pipeline, texts, batch_sizes, repeats, fh):
    prep = prep_fn(pipeline)
    det.predict_proba([prep(t) for t in texts[:8]])
    orders = {'random': list(texts)}
    orders['length_sorted'] = sorted(texts, key=len)
    for bs in batch_sizes:
        for order, tx in orders.items():
            if order == 'length_sorted' and bs == 1:
                continue
            for rep in range(repeats):
                for s in range(0, len(tx), bs):
                    batch = tx[s:s + bs]
                    t0 = time.perf_counter()
                    det.predict_proba([prep(t) for t in batch])
                    fh.write(json.dumps({'model': name, 'pipeline': pipeline, 'batch_size': bs, 'order': order, 'repeat': rep, 'n_items': len(batch), 'ms': (time.perf_counter() - t0) * 1000}) + '\n')
    fh.flush()

def time_normalizer_alone(texts, repeats, fh):
    """Cost of N by itself, independent of any model (Rev.2 M6)."""
    from src.normalize import normalize
    for rep in range(repeats):
        for t in texts:
            t0 = time.perf_counter()
            normalize(t)
            fh.write(json.dumps({'model': 'normalizer_only', 'pipeline': 'N', 'batch_size': 1, 'order': 'random', 'repeat': rep, 'n_items': 1, 'ms': (time.perf_counter() - t0) * 1000}) + '\n')
    fh.flush()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task3.yaml')
    ap.add_argument('--models', nargs='*', default=None)
    ap.add_argument('--skip-latency', action='store_true')
    ap.add_argument('--fresh', action='store_true', help='delete all previous revision outputs first (use it so that every number comes from ONE machine)')
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding='utf-8'))
    t3, rev = (cfg['task3'], cfg.get('revision', {}))
    seed = cfg['experiment']['seed']
    if args.fresh and OUT.exists():
        for f in OUT.iterdir():
            f.unlink()
    OUT.mkdir(parents=True, exist_ok=True)
    train, test, val = (read(cfg['data']['train_path']), read(cfg['data']['test_path']), read(t3['val_path']))
    nh = pd.read_csv(ROOT / t3['noisyhate_path'])
    np.savez_compressed(OUT / 'labels.npz', test=test.label.to_numpy(), val=val.label.to_numpy(), test_ids=test.id.astype(str).to_numpy())
    from src.revision_analysis import informal_mask
    np.save(OUT / 'informal_mask.npy', informal_mask(test.text))
    harm = test[test.label == 1]
    changed = {}
    for k in MAIN_TYPES + HELDOUT_TYPES:
        _, counts = perturb_many(harm.text.tolist(), harm.id.astype(str).tolist(), k, cfg['perturbations']['word_rate'], cfg['perturbations']['min_word_length'], seed)
        changed[k] = float(np.mean(np.array(counts) > 0))
    (OUT / 'changed_share.json').write_text(json.dumps(changed, indent=2))
    lat_n = rev.get('latency_n_texts', 1000)
    lat_texts = [test.text[i] for i in np.random.default_rng(seed).choice(len(test), lat_n, replace=False)]
    lat_fh = open(OUT / 'latency.jsonl', 'a', encoding='utf-8')
    if not args.skip_latency and (not (OUT / '.normalizer_timed').exists()):
        time_normalizer_alone(lat_texts, rev.get('latency_repeats', 3), lat_fh)
        (OUT / '.normalizer_timed').touch()
    specs = [m for m in cfg['models'] if m.get('enabled', True) and (not args.models or m['name'] in args.models)]
    for spec in specs:
        name = spec['name']
        heavy = spec.get('type') == 'hf_pipeline'
        flag = OUT / f'binary_only_{name}'
        if flag.exists():
            for f in OUT.glob(f'scores_{name}__*.npz'):
                f.unlink()
            flag.unlink()
        if heavy and rev.get('model_revision'):
            spec = {**spec, 'params': {**spec['params'], 'revision': rev['model_revision']}}
        det = None
        for pipeline in MAIN_PIPELINES + ABLATIONS:
            path = OUT / f'scores_{name}__{pipeline}.npz'
            if path.exists():
                log.info('[%s | %s] exists, skipped', name, pipeline)
                continue
            if det is None or getattr(det, 'trainable', False):
                try:
                    det = build_detector(spec, seed, cfg['runtime']['num_threads'])
                except Exception as e:
                    log.warning('[%s] cannot be loaded (%s); skipped. Fallback: python scripts/import_task3_decisions.py --model %s', name, e, name)
                    break
                if heavy:
                    (OUT / f'meta_{name}.json').write_text(json.dumps({'model_commit': getattr(det, 'model_commit', None), 'environment': environment_info()}, indent=2))
            prep = prep_fn(pipeline)
            if getattr(det, 'trainable', False):
                det.fit([prep(t) for t in train.text], train.label.tolist())
            jobs = build_jobs(test, val, nh, cfg, pipeline, heavy)
            t0 = time.time()
            arrays = {key: score(det, texts, prep) for key, texts in jobs.items()}
            np.savez_compressed(path, **arrays)
            log.info('[%s | %s] %d sets, %d texts, %.0f s', name, pipeline, len(jobs), sum((len(v) for v in jobs.values())), time.time() - t0)
            if pipeline in MAIN_PIPELINES and (not args.skip_latency):
                latency_runs(det, name, pipeline, lat_texts, t3['batch_sizes'], rev.get('latency_repeats', 3), lat_fh)
    lat_fh.close()
    (OUT / f'meta_run.json').write_text(json.dumps({'seed': seed, 'environment': environment_info()}, indent=2))
if __name__ == '__main__':
    main()
