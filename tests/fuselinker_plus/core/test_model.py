"""Task 2 unit tests for FuseLinkerPlus (384d, FunnelProjector 768->512->384, 3-Stage forward/loss).

Run from ROOT with the DGL venv:
  FuseLinker2026/.venv/bin/python -m unittest tests/fuselinker_plus/core/test_model.py -v
"""
import tempfile
import types
import unittest

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fuselinker_plus import data as D
from fuselinker_plus.fl_common import myutils
from fuselinker_plus.model import FunnelProjector, FuseLinkerPlus, GatedFusion, info_nce


def _make_args(**overrides):
    defaults = dict(
        n_hidden=384,
        projector_hidden=512,
        input_fusion="gate",
        w=0.5,
        fusion_scale=False,
        use_ppr=1,
        ppr_alpha=0.15,
        ppr_k=10,
        branch_mode="parallel",
        branch_fusion="mlp",
        residual=1,
        mask_head="relation",
        input_norm="minmax",
        freeze=False,
        dropout_input=0.2,
        dropout=0.2,
        num_bases=5,
        num_hidden_layers=1,
        use_self_loop=1,
        reg_param=0.01,
        cl_temperature=0.1,
        lambda_cl=1.0,
        lambda_mask=1.0,
    )
    defaults.update(overrides)
    return types.SimpleNamespace(**defaults)


def _toy_kg_and_embeddings(num_nodes=40, num_rels=4, num_edges=80, seed=42):
    rng = np.random.RandomState(seed)
    heads = rng.randint(0, num_nodes, size=num_edges)
    rels = rng.randint(0, num_rels, size=num_edges)
    tails = (heads + rng.randint(1, num_nodes, size=num_edges)) % num_nodes
    train_data = np.stack([heads, rels, tails], axis=1).astype(np.int64)

    gt = rng.randn(num_nodes, 768).astype(np.float32)
    gt /= np.linalg.norm(gt, axis=1, keepdims=True)
    nm = rng.randn(num_nodes, 768).astype(np.float32)
    nm /= np.linalg.norm(nm, axis=1, keepdims=True)
    return num_nodes, num_rels, train_data, gt, nm


class TestTask2Model(unittest.TestCase):
    def test_funnel_projector_shape_and_no_decoder_or_deg(self):
        N, R, _, gt, nm = _toy_kg_and_embeddings()
        args = _make_args()
        model = FuseLinkerPlus(N, R, gt, nm, args)
        self.assertIsInstance(model.graphtext_projector, FunnelProjector)
        self.assertIsInstance(model.name_projector, FunnelProjector)
        # Verify 768 -> 512 -> 384 funnel structure
        lin_layers = [m for m in model.name_projector.modules() if isinstance(m, nn.Linear)]
        self.assertEqual([(l.in_features, l.out_features) for l in lin_layers], [(768, 512), (512, 384)])
        # Verify Decoder (L_rec) and degree_head (L_deg) are completely absent
        self.assertFalse(hasattr(model, "name_autoencoder"))
        self.assertFalse(hasattr(model, "degree_head"))
        self.assertFalse(hasattr(model, "name_target"))

    def test_initial_gamma_is_half(self):
        N, R, _, gt, nm = _toy_kg_and_embeddings()
        args = _make_args(input_fusion="gate")
        model = FuseLinkerPlus(N, R, gt, nm, args)
        model.eval()
        node_ids = torch.arange(N, dtype=torch.long)
        with torch.no_grad():
            enc = model.encode_nodes(node_ids)
        self.assertEqual(enc["gamma"].shape, (N, 384))
        self.assertTrue(torch.allclose(enc["gamma"], torch.full((N, 384), 0.5), atol=1e-6))

    def test_info_nce_aligned_much_lower_than_random(self):
        torch.manual_seed(0)
        B, d = 64, 384
        base = F.normalize(torch.randn(B, d), dim=-1)
        # Nearly aligned second view vs independent random view
        aligned = F.normalize(base + 0.05 * torch.randn(B, d), dim=-1)
        random_view = F.normalize(torch.randn(B, d), dim=-1)

        loss_aligned = float(info_nce(base, aligned, temperature=0.1))
        loss_random = float(info_nce(base, random_view, temperature=0.1))
        self.assertLess(loss_aligned, 0.2)
        self.assertGreater(loss_random, 3.5)
        self.assertLess(loss_aligned, loss_random - 3.0)

    def test_three_stage_and_joint_forward_passes_shapes_and_finiteness(self):
        N, R, train_data, gt, nm = _toy_kg_and_embeddings(num_nodes=50, num_rels=5, num_edges=100)
        adj_list = myutils.get_adj(N, train_data)
        ppr = D.PPRAdjacency(N, train_data)

        for branch_mode, branch_fusion in (("parallel", "mlp"), ("parallel", "gate"), ("serial", "mlp")):
            with self.subTest(branch_mode=branch_mode, branch_fusion=branch_fusion):
                args = _make_args(branch_mode=branch_mode, branch_fusion=branch_fusion)
                model = FuseLinkerPlus(N, R, gt, nm, args)
                model.train()

                # 1. Stage 1A: only L_CL on node batch
                node_batch = torch.from_numpy(D.sample_node_batch(N, 32))
                loss_1a, parts_1a, enc_1a = model.forward_stage1a(node_batch)
                self.assertEqual(set(parts_1a.keys()), {"total", "cl"})
                self.assertEqual(enc_1a["g_unit"].shape, (32, 384))
                self.assertEqual(enc_1a["t_unit"].shape, (32, 384))
                self.assertTrue(torch.isfinite(loss_1a).all())
                loss_1a.backward()
                model.zero_grad()

                # 2. Stage 1B: only L_mask on subgraph (need_dm=False)
                b_1b = D.generate_subgraph_batch(
                    train_data, 40, 0.5, R, adj_list, None, 20, need_dm=False
                )
                uniq_v = torch.from_numpy(b_1b.uniq_v)
                edge_norm = myutils.node_norm_2_edge_norm(
                    b_1b.g_sub, torch.from_numpy(b_1b.node_norm).view(-1, 1)
                )
                ppr_adj = ppr.adjacency(b_1b.masked_global_pairs)
                loss_1b, parts_1b, h_1b, enc_1b = model.forward_stage1b(
                    b_1b.g_sub,
                    uniq_v,
                    torch.from_numpy(b_1b.edge_type),
                    edge_norm,
                    ppr_adj,
                    torch.from_numpy(b_1b.mask_pairs),
                    torch.from_numpy(b_1b.mask_labels),
                )
                self.assertEqual(set(parts_1b.keys()), {"total", "mask"})
                self.assertEqual(h_1b.shape, (len(uniq_v), 384))
                self.assertTrue(torch.isfinite(h_1b).all())
                self.assertTrue(torch.isfinite(loss_1b).all())
                loss_1b.backward()
                model.zero_grad()

                # 3. Stage 2: only L_DM on subgraph
                b_2 = D.generate_subgraph_batch(
                    train_data, 40, 0.5, R, adj_list, None, 20, need_dm=True
                )
                uniq_v2 = torch.from_numpy(b_2.uniq_v)
                edge_norm2 = myutils.node_norm_2_edge_norm(
                    b_2.g_sub, torch.from_numpy(b_2.node_norm).view(-1, 1)
                )
                ppr_adj2 = ppr.adjacency(b_2.masked_global_pairs)
                loss_2, parts_2, h_2, enc_2 = model.forward_stage2(
                    b_2.g_sub,
                    uniq_v2,
                    torch.from_numpy(b_2.edge_type),
                    edge_norm2,
                    ppr_adj2,
                    torch.from_numpy(b_2.dm_samples),
                    torch.from_numpy(b_2.dm_labels),
                )
                self.assertEqual(set(parts_2.keys()), {"total", "dm", "dm_pred"})
                self.assertEqual(h_2.shape, (len(uniq_v2), 384))
                self.assertTrue(torch.isfinite(h_2).all())
                self.assertTrue(torch.isfinite(loss_2).all())
                loss_2.backward()
                model.zero_grad()

                # 4. Joint mode: L_CL + L_mask + L_DM
                batch_dict = {
                    "uniq_v": uniq_v2,
                    "dm_samples": torch.from_numpy(b_2.dm_samples),
                    "dm_labels": torch.from_numpy(b_2.dm_labels),
                    "mask_pairs": torch.from_numpy(b_2.mask_pairs),
                    "mask_labels": torch.from_numpy(b_2.mask_labels),
                }
                h_j, enc_j = model.forward_train(
                    b_2.g_sub, uniq_v2, torch.from_numpy(b_2.edge_type), edge_norm2, ppr_adj2
                )
                loss_j, parts_j = model.get_loss(h_j, enc_j, batch_dict, stage="joint")
                self.assertEqual(set(parts_j.keys()), {"total", "dm", "dm_pred", "mask", "cl"})
                self.assertTrue(torch.isfinite(loss_j).all())

                # 5. Eval mode: full train graph -> [N, 384]
                model.eval()
                g_full, rel_full, norm_full = D.build_train_graph(N, R, train_data)
                with torch.no_grad():
                    h_eval, enc_eval = model.forward_eval(
                        g_full, rel_full, norm_full, ppr.adjacency()
                    )
                self.assertEqual(h_eval.shape, (N, 384))
                self.assertEqual(enc_eval["gamma"].shape, (N, 384))
                self.assertTrue(torch.isfinite(h_eval).all())

    def test_checkpoint_transfer_stage1a_to_1b_to_2(self):
        N, R, _, gt, nm = _toy_kg_and_embeddings(num_nodes=30, num_rels=3, num_edges=50)
        args = _make_args()
        with tempfile.TemporaryDirectory() as tmp:
            m1a = FuseLinkerPlus(N, R, gt, nm, args)
            opt1a = m1a.build_optimizer("stage1a", lr=1e-2)
            loss1a, _, _ = m1a.forward_stage1a(torch.arange(N))
            loss1a.backward()
            opt1a.step()
            p1a = f"{tmp}/checkpoint_stage1a.pt"
            torch.save({"state_dict": m1a.state_dict()}, p1a)

            # Load into fresh model for Stage 1B
            m1b = FuseLinkerPlus(N, R, gt, nm, args)
            m1b.load_stage1a_checkpoint(p1a)
            for k, v in m1a.graphtext_projector.state_dict().items():
                self.assertTrue(torch.equal(v, m1b.graphtext_projector.state_dict()[k]))
            for k, v in m1a.name_projector.state_dict().items():
                self.assertTrue(torch.equal(v, m1b.name_projector.state_dict()[k]))

            # Modify backbone in Stage 1B and save
            with torch.no_grad():
                m1b.gated_fusion.lin.bias.fill_(0.25)
            p1b = f"{tmp}/checkpoint_stage1b.pt"
            torch.save({"state_dict": m1b.state_dict()}, p1b)

            # Load into fresh model for Stage 2 and build Stage 2 optimizer (detaches mask_head)
            m2 = FuseLinkerPlus(N, R, gt, nm, args)
            m2.load_stage1b_checkpoint(p1b)
            self.assertTrue(
                torch.allclose(m2.gated_fusion.lin.bias, torch.full((384,), 0.25))
            )
            opt2 = m2.build_optimizer("stage2", lr=1e-3, lr_proj_stage2=3e-4)
            self.assertIsNone(m2.mask_head)
            self.assertEqual([g["lr"] for g in opt2.param_groups], [3e-4, 1e-3])


if __name__ == "__main__":
    unittest.main()
