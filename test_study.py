import csv
import json
import unittest
from pathlib import Path
from app import app
from study import (np, features, DATA, LABELS, split, train, masks, SINGLE,
                   expit, explain, PATCH, shift)


class StudyTests(unittest.TestCase):
    def test_protocol(self):
        for family in DATA:
            self.assertEqual(family.shape, (300, 64, 64, 3))
            np.testing.assert_array_equal(family[:150], DATA[0][:150])
            self.assertEqual(features(family[0]).shape, (1786,))
        for seed in range(10):
            tr, te = split(seed)
            self.assertFalse(set(tr) & set(te))
            self.assertEqual((len(tr),len(te),sum(LABELS[te])), (210,90,45))

    def test_single_vs_batch(self):
        idx = max(split(0)[1])
        d, (image, keep, erase) = explain(0,0,0,idx,25,'mean')
        w, bias = train(0,0)
        sign = 2*d['predicted']-1
        def prob(a):
            return expit(sign * (features(a) @ w + bias))
        scores = [prob(image)-prob(a) for a in masks(image,'mean',SINGLE)]
        np.testing.assert_allclose(d['scores'], scores, atol=1e-10)
        self.assertEqual(d['selected'], np.argsort(-np.array(scores))[:16].tolist())
        self.assertAlmostEqual(d['faith'], (prob(keep)-prob(erase))/2, places=10)
        selected = np.isin(PATCH, d['selected'])
        np.testing.assert_array_equal(np.where(selected[...,None], keep, erase), image)

    def test_saved_run_matches_inspector(self):
        with open('results/mean-25.csv') as f:
            row = next(csv.DictReader(f))
        values = [explain(0,0,0,i,25,'mean')[0] for i in split(0)[1]]
        for metric in ('faith','comp','suff','random'):
            self.assertAlmostEqual(float(row[metric]),np.mean([d[metric] for d in values]),places=9)

    def test_all_results(self):
        for fill in ['mean','black']:
            for budget in [10,25,40]:
                path = Path(f'results/{fill}-{budget}')
                summary = json.loads(path.with_suffix('.json').read_text())
                with path.with_suffix('.csv').open() as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual(len(rows),90)
                self.assertEqual(len(summary['rows']),9)
                for cell in summary['rows']:
                    selected = [r for r in rows if (r['source'],r['target']) == (cell['source'],cell['target'])]
                    self.assertEqual(len(selected),10)
                    for k in cell['sd']:
                        values = [float(r[k]) for r in selected]
                        self.assertAlmostEqual(np.mean(values),cell[k])
                        self.assertAlmostEqual(np.std(values,ddof=1),cell['sd'][k])
                    self.assertAlmostEqual(cell['faith'],(cell['comp']-cell['suff'])/2)

    def test_shift(self):
        d=shift(dict(faith=.492,accuracy=1), dict(faith=.498,accuracy=.5))
        self.assertAlmostEqual(d['cgfd'],-.006)
        self.assertAlmostEqual(d['fadi'],-1.01,places=2)

    def test_routes(self):
        with app.test_client() as c:
            with c.get('/') as r:
                self.assertEqual(r.status_code,200)
            self.assertEqual(c.get('/sample?source=66').status_code,400)
            self.assertEqual(c.get('/results/study.py').status_code,404)
            self.assertEqual(len(c.get('/results').json),6)
            d=c.get('/sample?source=1&target=2&seed=9&slot=89&budget=40&fill=black').json
            self.assertEqual(len(d['selected']),26)
            self.assertEqual(len(d['scores']),64)
            self.assertTrue(-.5 <= d['faith'] <= .5)


if __name__ == '__main__':
    unittest.main()
