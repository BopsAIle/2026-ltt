"""Comprehensive unit tests for FuseLinker-MoE."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from fuselinker_moe.model import FuseLinkerMoE, RelationGraph
from fuselinker_moe.path_expert import CompactPathEngine, PathExpertScorer


class TestFuseLinkerMoE(unittest.TestCase):
    def test_leave_target_out_zero_leakage_and_parity(self):
        np.random.seed(123)
        torch.manual_seed(123)
        N, R = 25, 3
        name_emb = np.random.randn(N, 64).astype(np.float32)
        base_edges = np.array(
            [
                [0, 0, 3],
                [3, 2, 2],
                [0, 1, 4],
                [4, 0, 5],
                [2, 1, 6],
                [6, 2, 7],
            ],
            dtype=np.int64,
        )
        with_target = np.concatenate([base_edges, np.array([[0, 1, 2]], dtype=np.int64)], axis=0)
        eng_clean = CompactPathEngine(N, R, base_edges, name_emb, device="cpu", knn_k=5)
        eng_with = CompactPathEngine(N, R, with_target, name_emb, device="cpu", knn_k=5)

        q_e, q_r, ans = torch.tensor([0]), torch.tensor([1]), torch.tensor([2])
        f_train = eng_with.compute_channels(q_e, q_r, target_ans=ans)
        f_clean = eng_clean.compute_channels(q_e, q_r, target_ans=None)
        # Channel 3 (text_hom) and Channel 0 (aa_2hop) on non-isolated pair must match removing edge (0,1,2)
        self.assertAlmostEqual(float(f_train[0, 0, 2]), float(f_clean[0, 0, 2]), places=6)
        self.assertAlmostEqual(float(f_train[0, 3, 2]), float(f_clean[0, 3, 2]), places=6)

        # Isolated edge (10, 1, 11): all 4 channels and PathExpertScorer output must be 0.0
        only_direct = np.concatenate([base_edges, np.array([[10, 1, 11]], dtype=np.int64)], axis=0)
        eng_iso = CompactPathEngine(N, R, only_direct, name_emb, device="cpu", knn_k=5)
        f_iso = eng_iso.compute_channels(torch.tensor([10]), torch.tensor([1]), target_ans=torch.tensor([11]))
        for c in range(CompactPathEngine.NUM_CHANNELS):
            self.assertAlmostEqual(float(f_iso[0, c, 11]), 0.0, places=6, msg=f"Channel {c} leaked!")

        scorer = PathExpertScorer(2 * R)
        sc = scorer(eng_iso, torch.tensor([10]), torch.tensor([1]), target_ans=torch.tensor([11]))
        self.assertAlmostEqual(float(sc[0, 11]), 0.0, places=6)

    def test_cold_start_invariance_router_and_chunk_parity(self):
        torch.manual_seed(42)
        np.random.seed(42)
        N, R = 40, 4
        train = np.array([[i % 30, i % R, (i + 4) % 30] for i in range(60)], dtype=np.int64)
        deg = np.bincount(np.concatenate([train[:, 0], train[:, 2]]), minlength=N)
        gt_emb = np.random.randn(N, 64).astype(np.float32)
        nm_emb = np.random.randn(N, 64).astype(np.float32)

        rg = RelationGraph(N, R, train, device="cpu")
        pe = CompactPathEngine(N, R, train, nm_emb, device="cpu", knn_k=5)
        model = FuseLinkerMoE(
            num_nodes=N,
            num_rels=R,
            graphtext_embeddings=gt_emb,
            name_embeddings=nm_emb,
            train_degree=deg,
            rel_graph=rg,
            path_engine=pe,
            dim=64,
            rgcn_layers=2,
            num_bases=8,
        )
        model.eval()
        with torch.no_grad():
            ctx = model.prepare(drop_edge=0.0)
            unseen = torch.arange(30, 40)
            self.assertLess(float((ctx["H_sem"][unseen] - ctx["H_cold"][unseen]).abs().max()), 1e-6)
            self.assertLess(float((ctx["H_rot_full"][unseen] - ctx["H_rot_cold"][unseen]).abs().max()), 1e-6)

            pi = model.router_probs(torch.tensor([0, 35]), torch.tensor([0, 1]))
            self.assertTrue(torch.allclose(pi.sum(dim=-1), torch.ones(2), atol=1e-6))
            self.assertTrue(
                bool((pi >= model.router_min - 1e-6).all() and (pi <= (1.0 - model.router_min) + 1e-6).all())
            )

            # Score parity on degree-0 query with vs without explicit cold_override_mask
            cm = torch.zeros(N, dtype=torch.bool)
            cm[35] = True
            s_a = model.score_all(torch.tensor([35]), torch.tensor([1]), ctx=ctx)
            s_b = model.score_all(torch.tensor([35]), torch.tensor([1]), ctx=ctx, cold_override_mask=cm)
            self.assertLess(float((s_a - s_b).abs().max()), 1e-5)

            # Chunked loss parity (lambda_cold=0 so deterministic)
            qe = torch.tensor([0, 1, 2, 3, 4])
            qr = torch.tensor([0, 1, 2, 3, 0])
            ans = torch.tensor([4, 5, 6, 7, 8])
            l_full, _ = model.compute_batch_loss(ctx, qe, qr, ans, lambda_cold=0.0, chunk_size=100)
            l_chunk, _ = model.compute_batch_loss(ctx, qe, qr, ans, lambda_cold=0.0, chunk_size=2)
            self.assertAlmostEqual(float(l_full), float(l_chunk), places=5)

    def test_oof_fold_gate_homolog_imputation_and_router_balance(self):
        torch.manual_seed(99)
        np.random.seed(99)
        N, R = 32, 3
        train = np.array([[i % 24, i % R, (i + 2) % 24] for i in range(48)], dtype=np.int64)
        deg = np.bincount(np.concatenate([train[:, 0], train[:, 2]]), minlength=N)
        gt_emb = np.random.randn(N, 64).astype(np.float32)
        nm_emb = np.random.randn(N, 64).astype(np.float32)
        # Make unseen node 30 a close text homolog of seen node 2
        nm_emb[30] = nm_emb[2] + 0.01 * np.random.randn(64).astype(np.float32)

        rg = RelationGraph(N, R, train, device="cpu")
        pe = CompactPathEngine(N, R, train, nm_emb, device="cpu", knn_k=5)
        model = FuseLinkerMoE(N, R, gt_emb, nm_emb, deg, rg, pe, dim=32, num_bases=4)

        # 1) Homolog path imputation gives unseen homolog node 30 positive path score without altering seen nodes
        sc_hom = PathExpertScorer(2 * R, homolog_impute=True)
        sc_raw = PathExpertScorer(2 * R, homolog_impute=False)
        sc_raw.load_state_dict(sc_hom.state_dict())
        with torch.no_grad():
            s_with = sc_hom(pe, torch.tensor([0]), torch.tensor([0]))
            s_without = sc_raw(pe, torch.tensor([0]), torch.tensor([0]))
            self.assertTrue(torch.allclose(s_with[0, :24], s_without[0, :24], atol=1e-6))
            self.assertGreater(float(s_with[0, 30]), float(s_without[0, 30]))

        # 2) Fold degree mask forces degree-0 behavior in _encode_inputs for context-isolated nodes
        fold_hd = torch.ones((N, 1))
        fold_hd[5] = 0.0
        model.set_graphtext_embeddings(gt_emb, fold_has_deg=fold_hd)
        model.eval()
        with torch.no_grad():
            z, z_cold = model._encode_inputs()
            self.assertTrue(torch.allclose(z[5], z_cold[5], atol=1e-6))
        model.set_graphtext_embeddings(gt_emb)

        # 3) Active lambda_bal contributes non-zero KL regularization & gradient to router_mlp
        model.train()
        ctx = model.prepare(drop_edge=0.0)
        l0, _ = model.compute_batch_loss(
            ctx, torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([2, 3]),
            lambda_cold=0.0, lambda_bal=0.0,
        )
        with torch.no_grad():
            model.router_mlp[-1].bias.copy_(torch.tensor([2.0, -2.0]))
        l1, _ = model.compute_batch_loss(
            ctx, torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([2, 3]),
            lambda_cold=0.0, lambda_bal=1.0,
        )
        self.assertNotAlmostEqual(float(l0), float(l1), places=4)
        l1.backward()
        self.assertIsNotNone(model.router_mlp[0].weight.grad)

    def test_ablation_modes_forward_and_backward(self):
        torch.manual_seed(7)
        np.random.seed(7)
        N, R = 30, 3
        train = np.array([[i % 24, i % R, (i + 3) % 24] for i in range(45)], dtype=np.int64)
        deg = np.bincount(np.concatenate([train[:, 0], train[:, 2]]), minlength=N)
        gt_emb = np.random.randn(N, 64).astype(np.float32)
        nm_emb = np.random.randn(N, 64).astype(np.float32)
        rg = RelationGraph(N, R, train, device="cpu")
        pe = CompactPathEngine(N, R, train, nm_emb, device="cpu", knn_k=5, use_ptype=False)

        for cfg in [
            dict(use_ind_expert=True, use_rotate_expert=False, fixed_router=False, rgcn_layers=2),
            dict(use_ind_expert=False, use_rotate_expert=True, fixed_router=False, rgcn_layers=2),
            dict(use_ind_expert=True, use_rotate_expert=True, fixed_router=True, rgcn_layers=0),
        ]:
            m = FuseLinkerMoE(N, R, gt_emb, nm_emb, deg, rg, pe, dim=32, num_bases=4, **cfg)
            m.train()
            ctx = m.prepare(drop_edge=0.1)
            loss, st = m.compute_batch_loss(ctx, torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([3, 4]))
            self.assertTrue(np.isfinite(st["total"]))
            loss.backward()


if __name__ == "__main__":
    unittest.main()
