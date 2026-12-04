import unittest
import torch
import numpy as np
from fuselinker_plus.model import FuseLinkerPlus
from fuselinker_plus.evaluate import beta_by_degree
from fuselinker_plus.train import CONFIGS

class TestBetaAndNewConfigs(unittest.TestCase):
    def test_new_configs_exist(self):
        expected = [
            "no-gnn_oof",
            "only-ppr_oof",
            "stage1a-only_gate",
            "stage1b-only_gate_oof",
            "alt-gate_hybrid",
        ]
        for cfg in expected:
            self.assertIn(cfg, CONFIGS, f"Missing config: {cfg}")
        self.assertEqual(CONFIGS["alt-gate_hybrid"]["graphtext_version"], "oof")
        self.assertEqual(CONFIGS["alt-gate_hybrid"]["stage2_graphtext_version"], "full")
        self.assertEqual(CONFIGS["alt-gate_hybrid"]["branch_fusion"], "gate")

    def test_beta_computation_and_degree_stats(self):
        import dgl
        torch.manual_seed(42)
        N = 20
        d_in = 768
        d_hid = 384
        num_rels = 5
        from types import SimpleNamespace
        args = SimpleNamespace(
            n_hidden=d_hid,
            projector_hidden=512,
            input_fusion="gate",
            use_ppr=1,
            branch_mode="parallel",
            branch_fusion="gate",
            mask_head="relation",
            input_norm="minmax",
            freeze=False,
            dropout_input=0.2,
            residual=1,
            fusion_scale=1,
            ppr_alpha=0.15,
            ppr_k=10,
            num_bases=24,
            num_hidden_layers=1,
            dropout=0.2,
            use_self_loop=1,
        )
        gt = np.random.randn(N, d_in).astype(np.float32)
        nm = np.random.randn(N, d_in).astype(np.float32)
        model = FuseLinkerPlus(
            num_nodes=N,
            num_rels=num_rels,
            graphtext_embeddings=gt,
            name_embeddings=nm,
            args=args,
        )
        
        # Build dummy graph
        src = torch.tensor([0, 1, 2, 3, 4, 5])
        dst = torch.tensor([1, 2, 3, 4, 5, 0])
        g = dgl.graph((src, dst), num_nodes=N)
        rel_ids = torch.tensor([0, 1, 2, 3, 4, 0])
        norm = torch.ones(6, 1)
        ppr_adj = torch.eye(N).to_sparse()
        
        h, enc = model.forward_eval(g, rel_ids, norm, ppr_adj=ppr_adj)
        self.assertIn("beta", enc)
        beta = enc["beta"]
        self.assertEqual(beta.shape, (N, d_hid))
        self.assertTrue(torch.all(beta >= 0.0) and torch.all(beta <= 1.0))

        # Test degree groupings
        train_degree = np.array([0, 1, 2, 3, 5, 10, 11, 25] + [1] * 12)
        stats = beta_by_degree(beta, train_degree)
        self.assertIn("beta_all", stats)
        self.assertIn("beta_deg_le2", stats)
        self.assertIn("beta_deg_3_10", stats)
        self.assertIn("beta_deg_gt10", stats)
        self.assertTrue(0.0 <= stats["beta_all"] <= 1.0)
        self.assertTrue(0.0 <= stats["beta_deg_le2"] <= 1.0)

if __name__ == "__main__":
    unittest.main()
