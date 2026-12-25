"""Xếp hạng ứng viên từ điểm của model, và gắn hạng của baseline."""
from __future__ import annotations

import unittest

import numpy as np

from tests.webdemo.toy import bundle4
from webdemo.graphindex import GraphIndex
from webdemo.labels import NodeLabels
from webdemo.predict import attach_baseline_ranks, rank_candidates


def _fixture():
    b = bundle4()
    # Điểm giảm dần theo chỉ số: node 0 cao nhất, node 3 thấp nhất.
    scores = np.array([10.0, 8.0, 6.0, 4.0], dtype=np.float64)
    return scores, GraphIndex(b), NodeLabels(b)


class TestRankCandidates(unittest.TestCase):
    def test_returns_k_candidates_sorted_by_score(self):
        s, gi, lb = _fixture()
        cands = rank_candidates(s, gi, lb, 0, 0, 1, k=2, hide_train=False)
        self.assertEqual([c.node for c in cands], [1, 2])
        self.assertEqual([c.rank for c in cands], [1, 2])

    def test_excludes_the_query_node_itself(self):
        s, gi, lb = _fixture()
        cands = rank_candidates(s, gi, lb, 0, 0, 1, k=4, hide_train=False)
        self.assertNotIn(0, [c.node for c in cands])

    def test_hides_train_answers_but_keeps_test_answers(self):
        s, gi, lb = _fixture()
        nodes = [c.node for c in rank_candidates(s, gi, lb, 0, 0, 1, k=4, hide_train=True)]
        self.assertNotIn(1, nodes)   # (0,0,1) nằm trong train
        self.assertIn(2, nodes)      # (0,0,2) nằm trong test: phải giữ

    def test_status_is_filled_from_graph_index(self):
        s, gi, lb = _fixture()
        by_node = {c.node: c.status for c in rank_candidates(s, gi, lb, 0, 0, 1, k=4, hide_train=False)}
        self.assertEqual(by_node[1], "train")
        self.assertEqual(by_node[2], "test")
        self.assertEqual(by_node[3], "new")

    def test_candidate_carries_name_and_type(self):
        s, gi, lb = _fixture()
        c = rank_candidates(s, gi, lb, 0, 0, 1, k=1, hide_train=False)[0]
        self.assertEqual(c.entity_id, "HSA:5139")
        self.assertEqual(c.node_type, "Gene")

    def test_k_larger_than_num_nodes_is_clamped(self):
        s, gi, lb = _fixture()
        self.assertEqual(len(rank_candidates(s, gi, lb, 0, 0, 1, k=999)), 2)

    def test_k_zero_or_negative_returns_empty_list(self):
        s, gi, lb = _fixture()
        self.assertEqual(rank_candidates(s, gi, lb, 0, 0, 1, k=0), [])
        self.assertEqual(rank_candidates(s, gi, lb, 0, 0, 1, k=-5), [])


class TestAttachBaselineRanks(unittest.TestCase):
    def test_attach_baseline_ranks_sets_rank_per_baseline(self):
        s, gi, lb = _fixture()
        cands = rank_candidates(s, gi, lb, 0, 0, 1, k=3, hide_train=False)
        # Baseline xếp ngược lại: node 3 cao nhất.
        attach_baseline_ranks(cands, {"popularity": np.array([1.0, 2.0, 3.0, 4.0])})
        by_node = {c.node: c.baseline_ranks["popularity"] for c in cands}
        self.assertEqual(by_node[3], 1)
        self.assertEqual(by_node[2], 2)
        self.assertEqual(by_node[1], 3)

    def test_tied_baseline_scores_get_mid_rank_not_best_rank(self):
        """Điểm bằng nhau phải ra hạng giữa. Hạng tốt nhất trong khối hoà
        khiến baseline trông giỏi hơn thực tế ở đúng cột dùng để đối chứng."""
        s, gi, lb = _fixture()
        cands = rank_candidates(s, gi, lb, 0, 0, 1, k=1, hide_train=False)
        # Node 1 (ứng viên) hoà 0 điểm với node 2 và 3; chỉ node 0 cao hơn.
        attach_baseline_ranks(cands, {"popularity": np.array([5.0, 0.0, 0.0, 0.0])})
        self.assertEqual(cands[0].baseline_ranks["popularity"], 3.0)

    def test_baseline_without_any_signal_reports_none_not_rank_one(self):
        """Vector toàn 0: baseline không có tín hiệu gì. Báo hạng 1 cho mọi ứng
        viên sẽ hiện thành 'baseline thắng model' ở mọi dòng."""
        s, gi, lb = _fixture()
        cands = rank_candidates(s, gi, lb, 0, 0, 1, k=3, hide_train=False)
        attach_baseline_ranks(cands, {"ppr": np.zeros(4)})
        for c in cands:
            self.assertIsNone(c.baseline_ranks["ppr"])

    def test_attach_baseline_ranks_leaves_dict_empty_when_nothing_given(self):
        s, gi, lb = _fixture()
        cands = rank_candidates(s, gi, lb, 0, 0, 1, k=1, hide_train=False)
        attach_baseline_ranks(cands, {})
        self.assertEqual(cands[0].baseline_ranks, {})


if __name__ == "__main__":
    unittest.main()
