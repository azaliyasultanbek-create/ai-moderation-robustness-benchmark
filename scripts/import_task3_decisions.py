"""Fallback: turn the Task 3 raw log (0/1 decisions, seed 42, tau = 0.5) into revision score files
for a model that has not been re-run with scripts/revision_experiments.py yet (e.g. RoBERTa when the
Hugging Face Hub is unreachable). Decisions are stored as scores 0.0 / 1.0 and the file is marked
`binary_only`, so src/revision_analysis.py uses them only for tau = 0.5 metrics and leaves threshold-free
metrics (ROC-AUC, matched FPR), extra seeds, held-out attacks and ablations empty.

Usage: python scripts/import_task3_decisions.py --model roberta_hate
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'data/raw/revision'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='roberta_hate')
    ap.add_argument('--log', default='data/raw/test_run.jsonl')
    a = ap.parse_args()
    y = np.load(OUT / 'labels.npz')['test']
    yv = np.load(OUT / 'labels.npz')['val']
    rows = [json.loads(l) for l in open(ROOT / a.log, encoding='utf-8')]
    seed = rows[0]['seed']
    for prep, pipe in (('raw', 'raw'), ('normalized', 'N')):
        arrays = {}
        for r in rows:
            if r['type'] != 'quality' or r['model'] != a.model or r['prep'] != prep:
                continue
            h = np.array([c == '1' for c in r['harm']], float)
            b = np.array([c == '1' for c in r['benign']], float)
            if r['dataset'] == 'noisyhate':
                arrays[f"noisyhate|{r['condition']}|0|0|all"] = h
                continue
            lab = y if r['dataset'] == 'tweeteval' else yv
            full = np.empty(len(lab))
            full[lab == 1] = h
            full[lab == 0] = b
            if r['dataset'] == 'val':
                arrays['val|none|0|0|all'] = full
            elif r['condition'] == 'none':
                arrays['tweeteval|none|0|0|all'] = full
            else:
                arrays[f"tweeteval|{r['condition']}|{seed}|0.5|all"] = full
        if not arrays:
            sys.exit(f'no quality lines for {a.model} in {a.log}')
        np.savez_compressed(OUT / f'scores_{a.model}__{pipe}.npz', **arrays)
    (OUT / f'binary_only_{a.model}').write_text('decisions imported from Task 3 log; re-run revision_experiments.py\n')
    print(f'imported {a.model} decisions from {a.log}')
if __name__ == '__main__':
    main()
