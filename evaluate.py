"""Compute all source/target cells, sharing identical masked inputs across models."""
import argparse
import csv
import json
from pathlib import Path
from study import (np, expit, DATA, LABELS, FAMILIES, SINGLE, BUDGETS, descriptors,
                   batch, split, train, masks, shift)
from sklearn.metrics import roc_auc_score


def evaluate(seeds, fill, budgets):
    groups = {}
    for target, images in enumerate(DATA):
        for index, a in enumerate(images):
            runs = [(seed, src) for seed in seeds if index in split(seed)[1] for src in range(3)]
            if not runs:
                continue
            weights, bias = map(np.asarray, zip(*(train(*reversed(r)) for r in runs)))
            logits = weights @ descriptors(target)[index] + bias
            signs = np.where(logits >= 0, 1, -1)
            masked = batch(masks(a, fill, SINGLE))
            drops = expit(-signs[:, None] * (weights @ masked.T + bias[:, None])) - expit(-abs(logits))[:, None]
            order = np.argsort(-drops, axis=1, kind='stable')
            random = {}
            for seed, _ in runs:
                if seed not in random:
                    rng = np.random.default_rng([seed, target, index])
                    random[seed] = [rng.permutation(64) for _ in range(5)]
            ranks = np.argsort([[o, *random[s]] for o, (s, _) in zip(order, runs)])
            for budget in budgets:
                sets, inverse = np.unique((ranks < BUDGETS[budget]).reshape(-1, 64),
                                          axis=0, return_inverse=True)
                def predict(erased):
                    values = weights @ batch(masks(a, fill, erased)).T + bias[:, None]
                    return expit(signs[:, None] * np.take_along_axis(values, inverse.reshape(-1, 6), 1))
                kept, erased = predict(~sets), predict(sets)
                f = (kept - erased) / 2
                for j, (seed, src) in enumerate(runs):
                    p = expit(abs(logits[j]))
                    groups.setdefault((budget, seed, src, target), []).append(
                        (LABELS[index], expit(logits[j]), f[j, 0], f[j, 1:].mean(),
                         p - erased[j, 0], p - kept[j, 0]))
        print(fill, FAMILIES[target], 'complete', flush=True)
    cells = {}
    for key, rows in sorted(groups.items()):
        y, prob, faith, rand, comp, suff = np.array(rows).T
        assert len(y) == 90 and sum(y) == 45
        cells[key] = dict(accuracy=np.mean((prob >= .5) == y), auc=roc_auc_score(y, prob),
                          rate=np.mean(prob >= .5), faith=faith.mean(), random=rand.mean(),
                          comp=comp.mean(), suff=suff.mean())
    for (budget, seed, src, tgt), cell in cells.items():
        cell.update(shift(cells[budget, seed, src, src], cell))
    return cells


def save(cells, seeds, fill, budgets):
    folder = Path('results')
    folder.mkdir(exist_ok=True)
    for budget in budgets:
        path = folder / f'{fill}-{budget}'
        metrics = list(next(iter(cells.values())))
        summary = []
        with path.with_suffix('.csv').open('w', newline='') as out:
            writer = csv.writer(out)
            writer.writerow(['seed', 'source', 'target', 'fill', 'budget', *metrics])
            for src, source in enumerate(FAMILIES):
                for tgt, target in enumerate(FAMILIES):
                    rows = [cells[budget, seed, src, tgt] for seed in seeds]
                    for seed, row in zip(seeds, rows):
                        writer.writerow([seed, source, target, fill, budget, *row.values()])
                    summary.append(dict(source=source, target=target,
                        **{k: np.mean([r[k] for r in rows]) for k in metrics},
                        sd={k: np.std([r[k] for r in rows], ddof=1) if len(rows)>1 else None for k in metrics}))
        path.with_suffix('.json').write_text(json.dumps(dict(seeds=list(seeds), fill=fill,
            budget=budget, rows=summary), indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sensitivity', action='store_true')
    args = parser.parse_args()
    seeds = range(10)
    for fill in (['mean','black'] if args.sensitivity else ['mean']):
        budgets = list(BUDGETS) if args.sensitivity else [25]
        save(evaluate(seeds, fill, budgets), seeds, fill, budgets)
