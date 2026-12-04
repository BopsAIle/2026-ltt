"""Unit tests for the Section 13.5 Proposed Best Model (FuseLinker+ Hybrid)."""
from __future__ import annotations

import argparse
import unittest

import torch

from fuselinker_plus.best import get_best_config
from fuselinker_plus.model import FuseLinkerPlus
from fuselinker_plus.train import (
    CONFIGS,
    FUSELINKER_PP_ABLATIONS,
    apply_config,
    build_parser,
)


class TestBestModelConfiguration(unittest.TestCase):
    def test_configs_contain_best_presets(self):
        self.assertIn("best", CONFIGS)
        self.assertIn("alt-gate_hybrid_best", CONFIGS)
        self.assertIn("alt-gate_hybrid_iter1b300", CONFIGS)
        self.assertIn("alt-gate_hybrid_iter1b600", CONFIGS)

    def test_get_best_config_dataset_hyperparameters(self):
        kegg = get_best_config("kegg50k")
        self.assertEqual(kegg["iterations_stage1a"], 800)
        self.assertEqual(kegg["iterations_stage1b"], 300)
        self.assertEqual(kegg["iterations_stage2"], 3500)
        self.assertEqual(kegg["graph_batch_size"], 250)
        self.assertEqual(kegg["run_suffix"], "_iter1b300")

        supp = get_best_config("suppkg_v1")
        self.assertEqual(supp["iterations_stage1a"], 1500)
        self.assertEqual(supp["iterations_stage1b"], 600)
        self.assertEqual(supp["iterations_stage2"], 2200)
        self.assertEqual(supp["graph_batch_size"], 2000)
        self.assertEqual(supp["run_suffix"], "_iter1b600")

        hetio = get_best_config("hetionet_aligned")
        self.assertEqual(hetio["iterations_stage1a"], 1000)
        self.assertEqual(hetio["iterations_stage1b"], 600)
        self.assertEqual(hetio["iterations_stage2"], 2500)
        self.assertEqual(hetio["graph_batch_size"], 2000)
        self.assertEqual(hetio["run_suffix"], "_iter1b600")

    def test_apply_config_auto_tuning(self):
        parser = build_parser()
        args = parser.parse_args(["--data", "kegg50k", "--config", "best"])
        args = apply_config(args)

        self.assertEqual(args.model, "plus")
        self.assertEqual(args.branch_fusion, "gate")
        self.assertEqual(args.use_ppr, 1)
        self.assertEqual(args.residual, 1)
        self.assertEqual(args.graphtext_version, "oof")
        self.assertEqual(args.stage2_graphtext_version, "full")
        self.assertEqual(args.stages, ("stage1a", "stage1b", "stage2"))
        self.assertEqual(args.iterations_stage1a, 800)
        self.assertEqual(args.iterations_stage1b, 300)
        self.assertEqual(args.iterations_stage2, 3500)
        self.assertEqual(args.graph_batch_size, 250)
        self.assertEqual(args.run_suffix, "_iter1b300")

    def test_best_model_architecture_instantiation(self):
        parser = build_parser()
        args = parser.parse_args(["--data", "kegg50k", "--config", "best"])
        args = apply_config(args)

        num_nodes = 50
        num_rels = 5
        gt_emb = torch.randn(num_nodes, 768)
        nm_emb = torch.randn(num_nodes, 768)

        model = FuseLinkerPlus(num_nodes, num_rels, gt_emb, nm_emb, args)

        # Check required architectural components from Section 13.5
        self.assertEqual(model.hidden_dim, 384)
        self.assertEqual(model.projector_hidden, 512)
        self.assertTrue(hasattr(model, "gated_fusion"))
        self.assertTrue(hasattr(model, "branch_gate"))
        self.assertTrue(hasattr(model, "rgcn"))
        self.assertTrue(model.use_ppr)

        # Check Funnel Projector dimensions
        self.assertEqual(model.graphtext_projector.net[0].out_features, 512)
        self.assertEqual(model.graphtext_projector.net[4].out_features, 384)
        self.assertEqual(model.name_projector.net[0].out_features, 512)
        self.assertEqual(model.name_projector.net[4].out_features, 384)

        # Forward pass on small node batch
        nodes = torch.tensor([0, 1, 2])
        out = model.encode_nodes(nodes)
        self.assertEqual(out["z"].shape, (3, 384))
        self.assertEqual(out["gamma"].shape, (3, 384))

    def test_heterogeneous_full_1vsall_activation_and_forward(self):
        from fuselinker_plus.model import CompactRelationGraph
        import numpy as np

        for dname in ("suppkg_v1", "hetionet_aligned"):
            parser = build_parser()
            args = parser.parse_args(["--data", dname, "--config", "best"])
            args = apply_config(args)
            self.assertEqual(args.full_1vsall, 1)
            self.assertTrue(args.freeze)

        num_nodes, num_rels = 30, 4
        gt_emb = torch.randn(num_nodes, 768)
        nm_emb = torch.randn(num_nodes, 768)
        train_data = np.array(
            [[i % 20, i % num_rels, (i + 3) % 20] for i in range(40)], dtype=np.int64
        )
        deg = np.bincount(np.concatenate([train_data[:, 0], train_data[:, 2]]), minlength=num_nodes)

        parser = build_parser()
        args = apply_config(parser.parse_args(["--data", "suppkg_v1", "--config", "best"]))
        model = FuseLinkerPlus(num_nodes, num_rels, gt_emb, nm_emb, args)
        model.set_train_degrees(deg)
        cg = CompactRelationGraph(num_nodes, num_rels, train_data, device="cpu")
        ppr_adj = torch.eye(num_nodes).to_sparse()

        model.eval()
        with torch.no_grad():
            h_all, h_cold, enc = model.forward_full_1vsall(cg, ppr_adj=ppr_adj, drop_edge=0.0)
            # Unseen degree-0 nodes (20..29) must have gamma == 0 and h_all == h_cold
            self.assertTrue(torch.allclose(enc["gamma"][20:], torch.zeros_like(enc["gamma"][20:])))
            self.assertTrue(torch.allclose(h_all[20:], h_cold[20:], atol=1e-5))

        model.train()
        h_all, h_cold, _ = model.forward_full_1vsall(cg, ppr_adj=ppr_adj, drop_edge=0.1)
        loss, parts = model.loss_full_1vsall(h_all, h_cold, torch.from_numpy(train_data[:8]))
        self.assertTrue(torch.isfinite(loss))

    def test_fuselinker_pp_5_modules_8_ablation_configs(self):
        from fuselinker_plus.model import CompactRelationGraph
        import numpy as np

        self.assertEqual(len(FUSELINKER_PP_ABLATIONS), 13)
        num_nodes, num_rels = 30, 4
        gt_emb = torch.randn(num_nodes, 768)
        nm_emb = torch.randn(num_nodes, 768)
        train_data = np.array(
            [[i % 20, i % num_rels, (i + 3) % 20] for i in range(40)], dtype=np.int64
        )
        deg = np.bincount(np.concatenate([train_data[:, 0], train_data[:, 2]]), minlength=num_nodes)
        ppr_adj = torch.eye(num_nodes).to_sparse()

        for cfg_name in FUSELINKER_PP_ABLATIONS:
            self.assertIn(cfg_name, CONFIGS)
            parser = build_parser()
            args = apply_config(parser.parse_args(["--data", "kegg50k", "--config", cfg_name]))
            self.assertEqual(args.full_1vsall, 1)
            if cfg_name == "ablation_no_freeze":
                self.assertFalse(args.freeze)
            else:
                self.assertTrue(args.freeze)

            model = FuseLinkerPlus(num_nodes, num_rels, gt_emb, nm_emb, args)
            model.set_train_degrees(deg)
            cg = CompactRelationGraph(
                num_nodes,
                num_rels,
                train_data,
                device="cpu",
                rel_balance_alpha=float(getattr(args, "rel_balance_alpha", 0.5)),
            )
            model.train()
            h_all, h_cold, enc = model.forward_full_1vsall(cg, ppr_adj=ppr_adj, drop_edge=0.1)
            self.assertEqual(h_all.shape, (num_nodes, 384))
            self.assertEqual(h_cold.shape, (num_nodes, 384))
            loss, parts = model.loss_full_1vsall(h_all, h_cold, torch.from_numpy(train_data[:8]))
            self.assertTrue(torch.isfinite(loss), f"Non-finite loss for {cfg_name}")
            if cfg_name == "ablation_no_cold_start":
                self.assertEqual(float(parts["dm_pred"]), 0.0)


if __name__ == "__main__":
    unittest.main()
