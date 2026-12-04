import unittest

from fuselinker_plus.embeddings import build_suppkg_v1 as B


def link(s, t, key, pmid=1, sent="x"):
    return {"source": s, "target": t, "key": key,
            "relations": [{"pmid": pmid, "sentence": sent, "conf": 0.9}]}


class TestNormalize(unittest.TestCase):
    def test_drops_other_relations_and_self_loops(self):
        tri = B.normalize([link("A", "B", "TREATS"), link("A", "B", "ISA"), link("C", "C", "TREATS")])
        self.assertEqual(set(tri), {("A", "TREATS", "B")})

    def test_symmetric_merged_into_one_canonical_triple(self):
        tri = B.normalize([link("B", "A", "INTERACTS_WITH", pmid=1),
                           link("A", "B", "INTERACTS_WITH", pmid=2),
                           link("D", "C", "COEXISTS_WITH")])
        self.assertEqual(set(tri), {("A", "INTERACTS_WITH", "B"), ("C", "COEXISTS_WITH", "D")})
        self.assertEqual(sorted(p[0] for p in tri[("A", "INTERACTS_WITH", "B")]), [1, 2])

    def test_directed_keeps_both_directions(self):
        tri = B.normalize([link("A", "B", "CAUSES"), link("B", "A", "CAUSES")])
        self.assertEqual(set(tri), {("A", "CAUSES", "B"), ("B", "CAUSES", "A")})

    def test_provenance_sanitised(self):
        tri = B.normalize([link("A", "B", "TREATS", sent="a\tb\nc")])
        self.assertEqual(tri[("A", "TREATS", "B")][0][2], "a b c")


class TestSplit(unittest.TestCase):
    def setUp(self):
        self.triples = [(f"n{i}", "TREATS", f"n{i + 1}") for i in range(500)]
        self.triples += [(f"n{i + 1}", "CAUSES", f"n{i}") for i in range(0, 500, 3)]   # same pair, other rel/dir

    def test_pairs_never_cross_splits(self):
        tr, va, te = B.split_by_pair(self.triples, seed=42)
        pair_split = {}
        for name, rows in (("tr", tr), ("va", va), ("te", te)):
            for h, _, t in rows:
                p = frozenset((h, t))
                self.assertEqual(pair_split.setdefault(p, name), name)
        self.assertEqual(sorted(tr + va + te), sorted(self.triples))

    def test_proportions_and_determinism(self):
        tr, va, te = B.split_by_pair(self.triples, seed=42)
        n_pairs = len({frozenset((h, t)) for h, _, t in self.triples})
        self.assertEqual(len({frozenset((h, t)) for h, _, t in tr}), round(0.8 * n_pairs))
        self.assertEqual(B.split_by_pair(self.triples, seed=42), (tr, va, te))
        self.assertNotEqual(B.split_by_pair(self.triples, seed=1), (tr, va, te))


class TestLeak(unittest.TestCase):
    def test_counts(self):
        tr = [("A", "TREATS", "B"), ("C", "CAUSES", "D")]
        te = [("B", "TREATS", "A"), ("A", "TREATS", "B"), ("D", "AFFECTS", "C"), ("E", "TREATS", "A"), ("A", "TREATS", "C")]
        rep = B.leak_report(tr, te)
        self.assertEqual(rep["exact"], 1)
        self.assertEqual(rep["reverse"], 1)
        self.assertEqual(rep["same_pair"], 3)
        self.assertEqual(rep["unseen_node_triples"], 1)
        self.assertEqual(rep["unseen_nodes"], 1)


class TestBaselines(unittest.TestCase):
    def test_reverse_copy_ranks_first(self):
        train = [("A", "TREATS", "B"), ("C", "TREATS", "D"), ("C", "TREATS", "E"), ("F", "TREATS", "E")]
        test = [("B", "TREATS", "A")]
        types = {x: "t" for x in "ABCDEF"}
        res = B.trivial_baselines(train, [], test, types)
        self.assertEqual(res["all"]["queries"], 2)
        self.assertEqual(res["reverse"]["rev_relpop"]["MRR"], 1.0)
        self.assertLess(res["reverse"]["relpop"]["MRR"], 1.0)


if __name__ == "__main__":
    unittest.main()
