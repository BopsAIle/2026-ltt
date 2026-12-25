"""Registry nạp lười checkpoint BioTriMoE, mỗi lúc giữ một dataset."""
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
                self.assertIn("fuselinker_moe", entry["checkpoint"])
                self.assertTrue(entry["checkpoint"].endswith(".pt"))

    def test_checkpoint_path_matches_the_flmoe_ckpt_layout(self):
        p = checkpoint_path("kegg50k", seed=43)
        self.assertEqual(p.parts[-2:], ("ckpts", "kegg50k_pubmedbert_s43.pt"))

    def test_checkpoint_path_maps_dataset_name_to_ckpt_stem(self):
        """Checkpoint dùng tên ngắn (`hetionet`, `suppkg`), API dùng tên thư mục dataset."""
        self.assertEqual(
            checkpoint_path("hetionet_aligned").name, "hetionet_pubmedbert_s42.pt"
        )
        self.assertEqual(checkpoint_path("suppkg_v1").name, "suppkg_pubmedbert_s42.pt")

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

    def test_path_expert_is_enabled_with_the_checkpoint_blend(self):
        self.assertTrue(self.loaded.model.path_active)
        self.assertAlmostEqual(self.loaded.blend, 0.9, places=3)
        self.assertAlmostEqual(float(self.loaded.model.path_blend), 0.9, places=3)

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


class TestRegistryIsThreadSafe(unittest.TestCase):
    def test_concurrent_get_loads_the_checkpoint_only_once(self):
        """Frontend gọi /relations và /examples cùng lúc; FastAPI chạy handler
        đồng bộ trong threadpool, nên hai request cùng vào `get`. Không khoá thì
        nạp hai bản checkpoint lên GPU — phá đúng quyết định 'một dataset mỗi
        lúc' mà spec chọn vì PrimeKG đã chiếm 7,9 GiB."""
        import threading
        import time

        calls = []
        live = []
        peak = [0]

        class SlowRegistry(Registry):
            def _load_checkpoint(self, ckpt, device, dataset):
                calls.append(ckpt)
                live.append(1)
                peak[0] = max(peak[0], len(live))
                time.sleep(0.4)
                live.pop()
                return _fake_loaded()

        reg = SlowRegistry(device="cpu")
        threads = [threading.Thread(target=lambda: reg.get("kegg50k")) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(calls), 1)
        self.assertEqual(peak[0], 1)


def _fake_loaded():
    """(model, kg, blend, ctx) giả, đủ cho Registry dựng LoadedDataset."""
    from tests.webdemo.toy import chain

    bundle = chain()

    class _Model:
        path_active = False
        path_blend = 0.0

        def set_path_active(self, active, blend=0.0):
            self.path_active = active
            self.path_blend = blend

        def eval(self):
            return self

        def prepare(self):
            return {}

    class _Inner:
        index2entity = dict(enumerate(bundle.entity_ids))
        index2relation = {0: ("head", "LINK", "tail")}

    class _KG:
        kg = _Inner()
        data_dir = "/nonexistent"
        num_nodes = bundle.num_nodes
        num_rels = bundle.num_rels
        train_data = bundle.train
        valid_data = bundle.valid
        test_data = bundle.test
        train_degree = bundle.train_degree

    return _Model(), _KG(), 0.9, {}


if __name__ == "__main__":
    unittest.main()
