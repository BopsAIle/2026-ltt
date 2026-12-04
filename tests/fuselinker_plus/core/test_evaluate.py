"""Task 3 unit tests on a hand-calculable toy graph for all 4 slices and both protocols.

Run from ROOT with the DGL venv:
  FuseLinker2026/.venv/bin/python -m unittest tests/fuselinker_plus/core/test_evaluate.py -v
"""
import unittest

import numpy as np
import torch

from fuselinker_plus import evaluate as E


class TestTask3Evaluate(unittest.TestCase):
    def setUp(self):
        # 6 nodes:
        #   Nodes {0, 1, 2, 3} appear in train (V_train).
        #   Nodes {4, 5} do NOT appear in train (unseen in train).
        # Scores for (h, r=0, t) = v[h] * 1.0 * v[t] with v = [6, 5, 4, 3, 2, 1].
        self.emb = torch.tensor([[6.0], [5.0], [4.0], [3.0], [2.0], [1.0]], dtype=torch.float32)
        self.w = torch.tensor([[1.0]], dtype=torch.float32)

        # Train triples: (0, 0, 2) is known in train (so c=0 is filtered for head query (?, 0, 2))
        self.train_data = np.array(
            [
                [0, 0, 2],
                [0, 0, 3],
                [1, 0, 3],
            ],
            dtype=np.int64,
        )
        # Set train_degree to cover all 3 degree groups:
        #   node 0: 12 (>10 -> gt10)
        #   node 1: 5  (3..10 -> 3_10)
        #   node 2: 2  (<=2 -> le2)
        #   node 3: 1  (<=2 -> le2)
        #   node 4: 0  (<=2 -> le2, unseen)
        #   node 5: 0  (<=2 -> le2, unseen)
        self.train_degree = np.array([12, 5, 2, 1, 0, 0], dtype=np.int64)

        # Test triples:
        #   e0 = (1, 0, 2) -> c1_train_seen (both 1, 2 in V_train)
        #   e1 = (3, 0, 4) -> c2_one_seen   (3 in V_train, 4 not in V_train)
        #   e2 = (4, 0, 5) -> c3_both_unseen(both 4, 5 not in V_train)
        self.test_data = np.array(
            [
                [1, 0, 2],
                [3, 0, 4],
                [4, 0, 5],
            ],
            dtype=np.int64,
        )
        self.total_data = np.concatenate([self.train_data, self.test_data], axis=0)

    def test_slice_partition_property(self):
        train_nodes = self.train_degree > 0
        masks = E.slice_masks(self.test_data, train_nodes)
        self.assertEqual(int(masks["c1_train_seen"].sum()), 1)
        self.assertEqual(int(masks["c2_one_seen"].sum()), 1)
        self.assertEqual(int(masks["c3_both_unseen"].sum()), 1)
        self.assertEqual(int(masks["c4_overall"].sum()), 3)
        self.assertEqual(
            masks["c1_train_seen"].sum()
            + masks["c2_one_seen"].sum()
            + masks["c3_both_unseen"].sum(),
            masks["c4_overall"].sum(),
        )

    def test_full_protocol_exact_hand_ranks(self):
        # Hand-calculated full filtered ranks (head queries e0,e1,e2 then tail queries e0,e1,e2):
        # Head queries:
        #   e0 (?, 0, 2), ans=1: cand 0 filtered (in train_data) -> rank = 1
        #   e1 (?, 0, 4), ans=3: cands 0,1,2 beat 3              -> rank = 4
        #   e2 (?, 0, 5), ans=4: cands 0,1,2,3 beat 4            -> rank = 5
        # Tail queries:
        #   e0 (1, 0, ?), ans=2: cands 0,1 beat 2                -> rank = 3
        #   e1 (3, 0, ?), ans=4: cands 0,1,2,3 beat 4            -> rank = 5
        #   e2 (4, 0, ?), ans=5: cands 0,1,2,3,4 beat 5          -> rank = 6
        ranks = E.full_ranks(self.emb, self.w, self.test_data, self.total_data)
        np.testing.assert_allclose(ranks, [1.0, 4.0, 5.0, 3.0, 5.0, 6.0])

        rows = {
            (r["protocol"], r["slice"]): r
            for r in E.evaluate(
                self.emb,
                self.w,
                self.test_data,
                self.total_data,
                self.train_degree,
                protocols=("full",),
            )
        }
        # c1_train_seen: e0 -> ranks [1, 3]
        c1 = rows[("full", "c1_train_seen")]
        self.assertEqual(c1["n_edges"], 1)
        self.assertEqual(c1["n_queries"], 2)
        self.assertAlmostEqual(c1["MR"], 2.0)
        self.assertAlmostEqual(c1["MRR"], (1.0 + 1.0 / 3.0) / 2.0)
        self.assertAlmostEqual(c1["H@1"], 0.5)
        self.assertAlmostEqual(c1["H@3"], 1.0)
        # In c1: head answer is node 1 (deg 5 -> 3_10, rank 1), tail answer is node 2 (deg 2 -> le2, rank 3)
        self.assertAlmostEqual(c1["MRR_deg_3_10"], 1.0)
        self.assertAlmostEqual(c1["H1_deg_3_10"], 1.0)
        self.assertAlmostEqual(c1["MRR_deg_le2"], 1.0 / 3.0)
        self.assertAlmostEqual(c1["H1_deg_le2"], 0.0)
        self.assertTrue(np.isnan(c1["MRR_deg_gt10"]))

        # c2_one_seen: e1 -> ranks [4, 5]
        c2 = rows[("full", "c2_one_seen")]
        self.assertEqual(c2["n_edges"], 1)
        self.assertEqual(c2["n_queries"], 2)
        self.assertAlmostEqual(c2["MR"], 4.5)
        self.assertAlmostEqual(c2["MRR"], (1.0 / 4.0 + 1.0 / 5.0) / 2.0)
        self.assertAlmostEqual(c2["H@3"], 0.0)
        self.assertAlmostEqual(c2["H@10"], 1.0)

        # c3_both_unseen: e2 -> ranks [5, 6]
        c3 = rows[("full", "c3_both_unseen")]
        self.assertEqual(c3["n_edges"], 1)
        self.assertEqual(c3["n_queries"], 2)
        self.assertAlmostEqual(c3["MR"], 5.5)
        self.assertAlmostEqual(c3["MRR"], (1.0 / 5.0 + 1.0 / 6.0) / 2.0)

        # c4_overall: all 6 queries -> ranks [1, 4, 5, 3, 5, 6]
        c4 = rows[("full", "c4_overall")]
        self.assertEqual(c4["n_edges"], 3)
        self.assertEqual(c4["n_queries"], 6)
        self.assertAlmostEqual(c4["MR"], 4.0)
        self.assertAlmostEqual(
            c4["MRR"], (1.0 + 1.0 / 4.0 + 1.0 / 5.0 + 1.0 / 3.0 + 1.0 / 5.0 + 1.0 / 6.0) / 6.0
        )

    def test_sampled_protocol_exact_hand_ranks(self):
        # In `sampled` protocol (myutils.perturb_and_get_filtered_rank), `neg_sample_size_eval`
        # negative candidates not in `total_data` are drawn from `test_nodes` = {1, 2, 3, 4, 5}:
        #   - Query 0: e0 head (?, 0, 2), ans=1 has highest score in {1..5} -> rank is ALWAYS 1.
        #   - Query 5: e2 tail (4, 0, ?), ans=5 has lowest score in {1..5} (and (4,0,5) is in
        #     total_data so 5 is never drawn as a negative) -> all `neg_sample_size_eval` negatives
        #     beat 5, so rank is ALWAYS `1 + neg_sample_size_eval`!
        for k_neg in (4, 10, 100):
            ranks_s = E.sampled_ranks(
                self.emb,
                self.w,
                self.test_data,
                self.total_data,
                neg_sample_size_eval=k_neg,
                seed=42,
            )
            self.assertEqual(ranks_s[0], 1.0)
            self.assertEqual(ranks_s[5], float(1 + k_neg))

        # Furthermore, c4_overall of `sampled` must match original `myutils.calc_mrr` identically:
        import random
        from fuselinker_plus.fl_common import myutils

        random.seed(42)
        mr_orig, mrr_orig, hits_orig = myutils.calc_mrr(
            self.emb,
            self.w,
            torch.as_tensor(self.test_data, dtype=torch.long),
            torch.as_tensor(self.total_data, dtype=torch.long),
            neg_sample_size_eval=100,
            hits=[1, 3, 10],
            eval_p="filtered",
        )
        rows = {
            (r["protocol"], r["slice"]): r
            for r in E.evaluate(
                self.emb,
                self.w,
                self.test_data,
                self.total_data,
                self.train_degree,
                protocols=("sampled", "full"),
                neg_sample_size_eval=100,
                seed=42,
            )
        }
        self.assertEqual(len(rows), 8)  # 2 protocols x 4 slices
        s_c4 = rows[("sampled", "c4_overall")]
        self.assertAlmostEqual(s_c4["MR"], mr_orig, places=5)
        self.assertAlmostEqual(s_c4["MRR"], mrr_orig, places=5)
        self.assertAlmostEqual(s_c4["H@1"], float(hits_orig[1]), places=5)
        self.assertAlmostEqual(s_c4["H@3"], float(hits_orig[3]), places=5)
        self.assertAlmostEqual(s_c4["H@10"], float(hits_orig[10]), places=5)


if __name__ == "__main__":
    unittest.main()
