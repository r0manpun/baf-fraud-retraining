"""Regression checks for the supplied benchmark protocol and aggregate results."""
import unittest
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from fraud_retraining.protocol import METHODS, MODELS, DEFAULT_SEEDS, TEST_MONTHS, train_months, evaluation_plan
from fraud_retraining.metrics import choose_threshold, measurements, METRICS

ROOT = Path(__file__).resolve().parents[1]

class ProtocolTests(unittest.TestCase):
    def test_windows(self):
        for m in TEST_MONTHS:
            self.assertEqual(train_months('static', m), (0, 1))
            self.assertEqual(train_months('expanding', m), tuple(range(m-1)))
            self.assertEqual(train_months('sliding', m), (m-3, m-2))
            for method in METHODS:
                self.assertLess(max(train_months(method, m)), m-1)
    def test_fit_reuse(self):
        plan = evaluation_plan()
        self.assertEqual(len(plan), 9)
        self.assertEqual(sum(map(len, plan.values())), 15)
    def test_tied_scores(self):
        scores = np.array([0.1]*18+[0.9]*2)
        labels = np.zeros(20)
        threshold = choose_threshold(scores, labels)
        self.assertEqual(threshold, 0.9)
        self.assertEqual((scores > threshold).sum(), 0)
    def test_threshold_cap(self):
        scores = np.arange(100, dtype=float)
        self.assertEqual((scores > choose_threshold(scores, np.zeros(100))).sum(), 5)
    def test_fairness_counts(self):
        row = measurements(np.array([1,0,0,0,0]), np.array([False,False,False,True,True]), np.array([True,True,False,True,True]))
        self.assertEqual((row['tp'], row['fp'], row['tn']), (1,3,1))
        self.assertEqual(row['ratio'], .5)

class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = pd.read_csv(ROOT/'reference_results/monthly_metrics.csv')
        cls.summary = pd.read_csv(ROOT/'reference_results/summary.csv')
    def test_coverage(self):
        r = self.rows
        self.assertEqual(len(r), 180)
        self.assertEqual(set(r[['model','seed','method','month']].itertuples(index=False,name=None)), set(product(MODELS,DEFAULT_SEEDS,METHODS,TEST_MONTHS)))
        self.assertEqual(len(r.drop_duplicates(['model','seed','train_months'])),108)
    def test_windows_and_cap(self):
        for row in self.rows.itertuples():
            self.assertEqual(row.train_months, '-'.join(map(str,train_months(row.method,row.month))))
            self.assertEqual(row.validation_month,row.month-1)
            self.assertLessEqual(row.validation_fp,row.validation_genuine//20)
    def test_counts_and_rates(self):
        r = self.rows
        for a,b in [(r.tp+r.fn,r.fraud),(r.fp+r.tn,r.genuine),(r.fraud+r.genuine,r.n),(r.fp_under50+r.fp_50plus,r.fp),(r.genuine_under50+r.genuine_50plus,r.genuine),(r.tp/r.fraud,r.recall),(r.fp/r.genuine,r.test_fpr),(r.fp_under50/r.genuine_under50,r.fpr_under50),(r.fp_50plus/r.genuine_50plus,r.fpr_50plus),(r.fpr_under50/r.fpr_50plus,r.ratio),((r.ratio-1).abs(),r.distance)]:
            np.testing.assert_allclose(a,b)
    def test_summary(self):
        expected = self.rows.groupby(['model','method'])[list(METRICS)].mean().sort_index()
        actual = self.summary.set_index(['model','method'])[list(METRICS)].sort_index()
        np.testing.assert_allclose(expected,actual)
    def test_month_three(self):
        r = self.rows[self.rows.month.eq(3)]
        self.assertTrue(r.groupby(['model','seed'])[['tp','fp','threshold']].nunique().eq(1).all().all())

if __name__ == '__main__':
    unittest.main()
