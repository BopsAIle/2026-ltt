import unittest

import numpy as np

from fuselinker_plus.embeddings import encode as E


class TestRegistry(unittest.TestCase):
    def test_encoders_and_file_names(self):
        self.assertEqual(set(E.ENCODERS), {"pubmedbert", "bert", "flant5"})
        self.assertEqual(E.ENCODERS["pubmedbert"]["model"], "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext")
        self.assertEqual(E.ENCODERS["flant5"]["arch"], "t5-encoder")
        self.assertEqual(E.name_file("bert"), "fp_name_bert_768.npy")
        self.assertEqual(E.graphtext_file("flant5", "fold1"), "fp_graphtext_flant5_768_fold1.npy")
        self.assertEqual(E.graphtext_file("pubmedbert", "full"), "fp_graphtext_pubmedbert_768_full.npy")
        # caches must be separate per encoder (an md5(string) key is only valid for one model)
        dirs = {E.cache_dir(s) for s in E.ENCODERS}
        self.assertEqual(len(dirs), 3)
        self.assertEqual(E.cache_dir("pubmedbert"), E.CACHE_DIR)          # existing cache stays valid


class TestRealEncoders(unittest.TestCase):
    """Loads the real (local) checkpoints on CPU; checks shape, norm and padding-invariance of masked mean-pool."""

    def check(self, slug):
        enc = E.Encoder(slug, device="cpu", batch=8)
        short = "Gene. interacts with: UBC (ubiquitin C)."
        long = short + " " + " ".join(["amyloid beta precursor protein"] * 12)
        alone = enc([short])
        padded = enc([short, long])
        self.assertEqual(alone.shape, (1, 768))
        np.testing.assert_allclose(np.linalg.norm(padded, axis=1), 1, atol=1e-3)
        cos = float(alone[0] @ padded[0])
        self.assertGreater(cos, 0.999, f"{slug}: pooled vector changes with padding ({cos})")
        self.assertLess(float(padded[0] @ padded[1]), 0.9999)

    def test_bert(self):
        self.check("bert")

    def test_flant5(self):
        self.check("flant5")


if __name__ == "__main__":
    unittest.main()
