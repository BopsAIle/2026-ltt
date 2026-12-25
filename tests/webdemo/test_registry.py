"""Registry nạp lười checkpoint PrismLink-Lite, mỗi lúc giữ một dataset."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from webdemo.registry import DATASETS, Registry, available_datasets, checkpoint_path


class TestRegistryMetadata(unittest.TestCase):
    def test_available_datasets_lists_all_four(self):
        names = [d["name"] for d in available_datasets()]
        self.assertEqual(names, list(DATASETS))

    def test_available_datasets_reports_checkpoint_presence(self):
        for entry in available_datasets():
            with self.subTest(dataset=entry["name"]):
                self.assertIsInstance(entry["available"], bool)
                self.assertIn("best.pt", entry["checkpoint"])

    def test_checkpoint_path_matches_runs_layout(self):
        p = checkpoint_path("kegg50k", seed=43)
        self.assertEqual(p.parts[-3:], ("kegg50k", "pubmedbert_s43_cs", "best.pt"))

    def test_unknown_dataset_raises_key_error(self):
        with self.assertRaises(KeyError):
            Registry(device="cpu").get("nosuch")


@unittest.skipUnless(torch.cuda.is_available(), "cần GPU")
class TestRegistryLoadsKegg50k(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = Registry()
        cls.loaded = cls.reg.get("kegg50k")

    def test_bundle_matches_the_dataset_on_disk(self):
        self.assertEqual(self.loaded.bundle.num_nodes, 16201)
        self.assertEqual(self.loaded.bundle.num_rels, 9)
        self.assertIn("DRUG_TARGET_GENE", self.loaded.bundle.relation_names)

    def test_pairwise_scorer_is_enabled_with_the_checkpoint_blend(self):
        self.assertTrue(self.loaded.model.pairwise_active)
        self.assertAlmostEqual(self.loaded.blend, 0.4, places=3)
        self.assertAlmostEqual(float(self.loaded.model.pairwise_blend), 0.4, places=3)

    def test_score_returns_one_finite_score_per_node(self):
        s = self.reg.score(self.loaded, 5, 1, 1)
        self.assertEqual(s.shape, (16201,))
        self.assertTrue(np.isfinite(s).all())

    def test_head_side_scoring_differs_from_tail_side(self):
        tail = self.reg.score(self.loaded, 5, 1, 1)
        head = self.reg.score(self.loaded, 5, 1, 0)
        self.assertFalse(np.allclose(tail, head))

    def test_repeated_get_returns_the_same_loaded_object(self):
        self.assertIs(self.reg.get("kegg50k"), self.loaded)

    def test_loaded_name_reports_the_resident_dataset(self):
        self.assertEqual(self.reg.loaded_name, "kegg50k")


@unittest.skipUnless(torch.cuda.is_available(), "cần GPU")
class TestRegistrySwitchesDataset(unittest.TestCase):
    def test_switching_dataset_frees_the_previous_one(self):
        reg = Registry()
        first = reg.get("kegg50k")
        after_first = torch.cuda.memory_allocated()
        second = reg.get("hetionet_aligned")
        self.assertEqual(reg.loaded_name, "hetionet_aligned")
        self.assertIsNot(second, first)
        # Hetionet lớn hơn kegg50k, nhưng nếu kegg50k không được giải phóng thì
        # bộ nhớ sẽ cộng dồn cả hai.
        self.assertLess(torch.cuda.memory_allocated(), after_first * 3)


if __name__ == "__main__":
    unittest.main()
