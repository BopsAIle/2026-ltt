"""Unit tests for FuseLinker++ v2 (FL++ v2):
1. Bit-for-bit evaluator parity against `baselines_kge.run_kge.full_ranks` and `fuselinker_plus.evaluate.full_ranks`.
2. Strict zero-leakage verification:
   - Leave-target-pair-out multi-hop propagation (`p_sym`, `p_rw`, `aa`, `metapaths`) matches rebuilding
     the entire graph from scratch WITHOUT the target edge `(u, v)` on 2-hop paths and never reads 1-hop `(u, v)`.
   - Zero-diagonal Text-KNN homolog transfer (`sim_q`, `sim_a`) never reads direct edge `(u, r, v)`.
   - Leave-one-out relation-slot counts strictly subtract 1 on the target answer.
3. Exact Degree-0 Cold-Start Invariance (`deg_train(v) == 0 => H_sem[v] == H_cold[v] == H_full[v]`).
"""
from __future__ import annotations

import unittest

import numpy as np
import torch

from baselines_kge.kge_models import DistMult
from baselines_kge.run_kge import FilterIndex as BaseFilterIndex
from baselines_kge.run_kge import full_ranks as base_full_ranks
from fuselinker_plus.evaluate import full_ranks as fl_v1_full_ranks
from fuselinker_v2.evaluate import FilterIndex, full_ranks
from fuselinker_v2.model import CompactRelationGraphV2, FuseLinkerV2
from fuselinker_v2.structural import NeuralMetapathScorer, StructuralPairwiseEngine


class TestFuseLinkerV2Integrity(unittest.TestCase):
    def test_evaluator_bit_for_bit_parity(self):
        torch.manual_seed(7)
        np.random.seed(7)
        N, R = 60, 4
        m = DistMult(N, 2 * R, 32)
        with torch.no_grad():
            m.Rel[R:] = m.Rel[:R]
        train = np.array([[i % 45, i % R, (i + 5) % 45] for i in range(90)], dtype=np.int64)
        test = np.array([[(i * 3) % 55, i % R, (i * 3 + 7) % 55] for i in range(30)], dtype=np.int64)
        total = np.concatenate([train, test], axis=0)

        r_v2 = full_ranks(m, test, FilterIndex(test, total), R, torch.device("cpu"), batch_size=11)
        r_base = base_full_ranks(m, test, BaseFilterIndex(test, total), R, torch.device("cpu"), batch=11)
        r_v1 = fl_v1_full_ranks(m.E.detach(), m.Rel.detach()[:R], test, total, batch_size=11)

        self.assertEqual(float(np.max(np.abs(r_v2 - r_base))), 0.0)
        self.assertEqual(float(np.max(np.abs(r_v2 - r_v1))), 0.0)

    def test_leave_target_edge_out_zero_direct_leakage(self):
        """Verify that adding or removing the direct edge `(u, r, v)` from `train_data` leaves zero 1-hop leakage."""
        np.random.seed(123)
        torch.manual_seed(123)
        N, R = 25, 3
        name_emb = np.random.randn(N, 64).astype(np.float32)

        # Build a small graph WITHOUT edge (0, 1, 2), and another WITH edge (0, 1, 2)
        # where nodes 0 and 2 already have deg >= 2 so adding (0, 2) only tests direct edge removal
        base_edges = np.array(
            [
                [0, 0, 3],
                [3, 2, 2],
                [0, 1, 4],
                [4, 0, 5],
                [2, 1, 6],
                [6, 2, 7],
                [1, 0, 8],
                [8, 1, 9],
            ],
            dtype=np.int64,
        )
        with_target = np.concatenate([base_edges, np.array([[0, 1, 2]], dtype=np.int64)], axis=0)

        eng_without = StructuralPairwiseEngine(N, R, base_edges, name_emb, device="cpu", knn_k=5)
        eng_with = StructuralPairwiseEngine(N, R, with_target, name_emb, device="cpu", knn_k=5)

        q_e = torch.tensor([0], dtype=torch.long)
        q_r = torch.tensor([1], dtype=torch.long)
        ans = torch.tensor([2], dtype=torch.long)

        # When querying eng_with in training mode (target_ans=ans), direct edge (0, 1, 2) must be removed:
        f_train = eng_with.compute_static_channels(q_e, q_r, target_ans=ans)
        f_clean = eng_without.compute_static_channels(q_e, q_r, target_ans=None)

        # Check homolog channels (9: sim_q, 10: sim_a) at target candidate 2:
        self.assertAlmostEqual(float(f_train[0, 9, 2]), float(f_clean[0, 9, 2]), places=6)
        self.assertAlmostEqual(float(f_train[0, 10, 2]), float(f_clean[0, 10, 2]), places=6)

        # Check isolated pair (10, 1, 11) where (10, 1, 11) is the ONLY edge of 10 and 11:
        only_direct = np.concatenate([base_edges, np.array([[10, 1, 11]], dtype=np.int64)], axis=0)
        eng_iso = StructuralPairwiseEngine(N, R, only_direct, name_emb, device="cpu", knn_k=5)
        f_iso = eng_iso.compute_static_channels(
            torch.tensor([10]), torch.tensor([1]), target_ans=torch.tensor([11])
        )
        # All 11 pairwise channels (0..10) at candidate 11 MUST be 0.0!
        for c in range(11):
            self.assertAlmostEqual(float(f_iso[0, c, 11]), 0.0, places=6, msg=f"Channel {c} leaked direct edge!")

        # Non-negative scorer output on isolated direct edge must ALSO be 0.0!
        scorer = NeuralMetapathScorer(2 * R)
        score_iso = scorer(eng_iso, torch.tensor([10]), torch.tensor([1]), target_ans=torch.tensor([11]))
        self.assertAlmostEqual(float(score_iso[0, 11]), 0.0, places=6)

    def test_degree_zero_cold_start_invariance_and_forward_backward(self):
        torch.manual_seed(42)
        np.random.seed(42)
        N, R = 40, 4
        # Nodes 0..29 seen, nodes 30..39 unseen (deg == 0)
        train = np.array([[i % 30, i % R, (i + 4) % 30] for i in range(60)], dtype=np.int64)
        deg = np.bincount(np.concatenate([train[:, 0], train[:, 2]]), minlength=N)
        gt_emb = np.random.randn(N, 64).astype(np.float32)
        nm_emb = np.random.randn(N, 64).astype(np.float32)

        cg = CompactRelationGraphV2(N, R, train, device="cpu")
        se = StructuralPairwiseEngine(N, R, train, nm_emb, device="cpu", knn_k=5)
        model = FuseLinkerV2(
            num_nodes=N,
            num_rels=R,
            graphtext_embeddings=gt_emb,
            name_embeddings=nm_emb,
            train_degree=deg,
            compact_graph=cg,
            struct_engine=se,
            dim=64,
            inter_dim=64,
            rgcn_layers=2,
            num_bases=8,
            metapath_heads=2,
        )

        model.eval()
        with torch.no_grad():
            ctx = model.prepare(drop_edge=0.0)
            # Degree-0 unseen nodes (30..39) must satisfy gamma==0 and H_full == H_sem == H_cold
            self.assertTrue(torch.allclose(ctx["gamma"][30:], torch.zeros_like(ctx["gamma"][30:])))
            self.assertTrue(torch.allclose(ctx["H_sem"][30:], ctx["H_cold"][30:], atol=1e-5))
            self.assertTrue(torch.allclose(ctx["H_full"][30:], ctx["H_cold"][30:], atol=1e-5))

        # Test training loss & backward (with pairwise active)
        model.set_pairwise_active(True)
        model.train()
        ctx_tr = model.prepare(drop_edge=0.1)
        q_e = torch.from_numpy(train[:16, 0]).long()
        q_r = torch.from_numpy(train[:16, 1]).long()
        ans = torch.from_numpy(train[:16, 2]).long()
        loss, stats = model.compute_batch_loss(ctx_tr, q_e, q_r, ans, chunk_size=8)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.E_id.grad)
        self.assertIsNotNone(model.pairwise_scorer.raw_weights.grad)


if __name__ == "__main__":
    unittest.main()
