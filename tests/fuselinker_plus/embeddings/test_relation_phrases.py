import unittest

from fuselinker_plus.embeddings.common import SPLITS, read_split
from fuselinker_plus.embeddings.relation_phrases import load_phrases


class TestPhrases(unittest.TestCase):
    def test_every_relation_covered_and_well_formed(self):
        table = load_phrases()
        for ds in ("kegg50k", "hetionet_aligned", "suppkg_v1"):
            with self.subTest(ds=ds):
                rels = {r for s in SPLITS for _, r, _ in read_split(ds, s)}
                self.assertEqual(set(table[ds]), rels)
                for r, p in table[ds].items():
                    self.assertTrue(set(p) in ({"out", "in"}, {"sym"}), (r, p))
                    self.assertTrue(all(isinstance(v, str) and v.strip() for v in p.values()))

    def test_symmetric_lists(self):
        t = load_phrases()
        self.assertEqual({r for r, p in t["hetionet_aligned"].items() if "sym" in p}, {"GiG", "GcG", "CrC", "DrD"})
        self.assertEqual({r for r, p in t["suppkg_v1"].items() if "sym" in p}, {"COEXISTS_WITH", "INTERACTS_WITH"})
        self.assertFalse(any("sym" in p for p in t["kegg50k"].values()))


if __name__ == "__main__":
    unittest.main()
