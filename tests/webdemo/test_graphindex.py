"""Chỉ mục đồ thị: trạng thái cạnh, đáp án đã biết, lân cận, adjacency."""
from __future__ import annotations

import unittest

import numpy as np

from tests.webdemo.toy import bundle4
from webdemo.graphindex import GraphIndex


class TestGraphIndex(unittest.TestCase):
    def test_status_train_valid_test_new(self):
        gi = GraphIndex(bundle4())
        self.assertEqual(gi.status(0, 0, 1), "train")
        self.assertEqual(gi.status(1, 0, 2), "valid")
        self.assertEqual(gi.status(0, 0, 2), "test")
        self.assertEqual(gi.status(0, 0, 3), "new")

    def test_known_answers_tail_side_spans_all_splits(self):
        self.assertEqual(sorted(GraphIndex(bundle4()).known_answers(0, 0, 1).tolist()), [1, 2])

    def test_known_answers_head_side(self):
        self.assertEqual(GraphIndex(bundle4()).known_answers(1, 0, 0).tolist(), [0])

    def test_neighbors_tags_split_and_covers_both_directions(self):
        got = {(n["h"], n["t"], n["split"]) for n in GraphIndex(bundle4()).neighbors(1)}
        self.assertEqual(got, {(0, 1, "train"), (1, 2, "valid")})

    def test_neighbors_respects_limit(self):
        self.assertEqual(len(GraphIndex(bundle4()).neighbors(0, limit=1)), 1)

    def test_adjacency_is_symmetric_and_train_only(self):
        A = GraphIndex(bundle4()).adjacency
        self.assertEqual(A[0, 1], 1)
        self.assertEqual(A[1, 0], 1)
        self.assertEqual(A[1, 2], 0)

    def test_degree_is_zero_for_isolated_node(self):
        self.assertEqual(int(GraphIndex(bundle4()).degree[3]), 0)

    def test_train_relation_is_a_real_relation_of_that_edge(self):
        """Hai node nối nhau bằng nhiều relation: phải trả một trong số đó."""
        b = bundle4()
        b.num_rels = 3
        b.relation_names = ["R0", "R1", "R2"]
        b.train = np.array([[0, 0, 1], [0, 1, 1]], dtype=np.int64)
        gi = GraphIndex(b)
        self.assertIn(gi.train_relation(0, 1), (0, 1))

    def test_train_relation_is_none_without_edge(self):
        self.assertIsNone(GraphIndex(bundle4()).train_relation(0, 3))


if __name__ == "__main__":
    unittest.main()
