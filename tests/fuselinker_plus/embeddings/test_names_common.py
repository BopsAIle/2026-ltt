import pickle
import unittest

from fuselinker_plus.embeddings import names
from fuselinker_plus.embeddings.common import dataset_dir, first_appearance_order, node_order


class TestOrder(unittest.TestCase):
    def test_first_appearance_head_before_tail(self):
        train = [("a", "r", "b"), ("c", "r", "a")]
        valid = [("d", "r", "b")]
        test = [("b", "r", "e")]
        self.assertEqual(first_appearance_order([train, valid, test]), ["a", "b", "c", "d", "e"])

    def test_matches_existing_entity2index(self):
        for ds in ("kegg50k", "hetionet_aligned", "suppkg_v1"):
            with self.subTest(ds=ds):
                with open(dataset_dir(ds) / "entity2index.pkl", "rb") as f:
                    e2i = pickle.load(f)
                order = node_order(ds)
                self.assertEqual(len(order), len(e2i))
                self.assertEqual({n: i for i, n in enumerate(order)}, e2i)


class TestCleaning(unittest.TestCase):
    def test_kegg_gene(self):
        self.assertEqual(names.clean_kegg_gene("PLCE1, NPHS3, PLCE; phospholipase C epsilon 1"),
                         "PLCE1 (phospholipase C epsilon 1)")
        self.assertEqual(names.clean_kegg_gene("neuroblastoma breakpoint family member 1-like"),
                         "neuroblastoma breakpoint family member 1-like")

    def test_kegg_drug(self):
        self.assertEqual(names.clean_kegg_drug("Olprinone hydrochloride hydrate (JAN); Coretec (TN)"),
                         "Olprinone hydrochloride hydrate")
        self.assertEqual(names.clean_kegg_drug("Water (JP19/USP); Purified water (JP19)"), "Water")
        self.assertEqual(names.clean_kegg_drug("Nadide (JAN/USAN/INN); NAD"), "Nadide")
        # lower-case parenthesis is part of the name and must stay
        self.assertEqual(names.clean_kegg_drug("Vitamin E (alpha-tocopherol)"), "Vitamin E (alpha-tocopherol)")

    def test_pathway_and_first(self):
        self.assertEqual(names.clean_pathway("cAMP signaling pathway - Homo sapiens (human)"), "cAMP signaling pathway")
        self.assertEqual(names.clean_first("Alzheimer disease; Dementia due to Alzheimer disease"), "Alzheimer disease")
        self.assertEqual(names.clean_first("TIAM1 gene|TIAM1"), "TIAM1 gene")

    def test_idisk_semtype_labels_follow_plan(self):
        self.assertEqual(names.IDISK_SEMTYPES["dsp"], "Dietary Supplement Product")

    def test_unnamed(self):
        self.assertEqual(names.unnamed("KEGG network"), "an unnamed KEGG network")
        self.assertEqual(names.unnamed("Disease"), "an unnamed disease")


if __name__ == "__main__":
    unittest.main()
