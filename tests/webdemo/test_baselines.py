"""Baseline đối chứng: Popularity, Adamic-Adar, PPR."""
from __future__ import annotations

import unittest

import numpy as np

from tests.webdemo.toy import chain, popularity_bundle, star
from webdemo.baselines import (
    BASELINES,
    adamic_adar_scores,
    popularity_scores,
    ppr_scores,
)
from webdemo.graphindex import GraphIndex


def _chain() -> GraphIndex:
    return GraphIndex(chain())


class TestBaselines(unittest.TestCase):
    def test_popularity_counts_answers_per_relation(self):
        s = popularity_scores(GraphIndex(popularity_bundle()), 0, 0, 1)
        self.assertEqual(float(s[2]), 2.0)
        self.assertEqual(float(s[1]), 1.0)

    def test_popularity_is_zero_for_unseen_relation_slot(self):
        s = popularity_scores(GraphIndex(popularity_bundle()), 0, 1, 1)
        self.assertEqual(float(s.sum()), 0.0)

    def test_adamic_adar_prefers_shared_neighbour_of_low_degree(self):
        s = adamic_adar_scores(GraphIndex(star()), 0, 0, 1)
        self.assertGreater(s[3], s[8])

    def test_adamic_adar_all_zero_for_degree_zero_query(self):
        s = adamic_adar_scores(_chain(), 4, 0, 1)
        self.assertEqual(float(s.sum()), 0.0)

    def test_ppr_all_zero_for_degree_zero_query(self):
        s = ppr_scores(_chain(), 4, 0, 1)
        self.assertTrue(np.isfinite(s).all())
        self.assertEqual(float(s[:4].sum()), 0.0)

    def test_ppr_decays_with_distance(self):
        s = ppr_scores(_chain(), 0, 0, 1)
        self.assertGreater(s[1], s[2])
        self.assertGreater(s[2], s[3])

    def test_every_baseline_returns_vector_of_length_n(self):
        gi = _chain()
        for name, fn in BASELINES.items():
            with self.subTest(baseline=name):
                s = fn(gi, 0, 0, 1)
                self.assertEqual(s.shape, (gi.N,))
                self.assertEqual(s.dtype, np.float64)


if __name__ == "__main__":
    unittest.main()
