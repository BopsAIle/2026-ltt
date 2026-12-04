import tempfile
import unittest
from pathlib import Path

import numpy as np

from fuselinker_plus.embeddings import checks as C
from fuselinker_plus.embeddings import encode as E
from fuselinker_plus.embeddings import features as F
from fuselinker_plus.embeddings import folds as FO
from fuselinker_plus.embeddings import verbalize as V

PH = {"T": {"out": "treats", "in": "is treated by"}, "I": {"sym": "interacts with"}}


def names(ids, typ="Thing"):
    return {n: {"name": f"name_{n}", "type": typ, "no_name": False} for n in ids}


def toy_train(n=60):
    rows = [(f"n{i}", "T", f"n{(i * 7 + 3) % n}") for i in range(n)]
    rows += [(f"n{i}", "I", f"n{(i + 1) % n}") for i in range(n)]
    rows += [(f"n{(i + 1) % n}", "T", f"n{i}") for i in range(0, n, 5)]          # same pair, other direction
    return [r for r in rows if r[0] != r[2]]


class TestFolds(unittest.TestCase):
    def test_pairs_stay_in_one_fold_and_balanced(self):
        tr = toy_train()
        f = FO.assign_folds(tr, k=3, seed=42)
        self.assertEqual(len(f), len(tr))
        where = {}
        for (h, _, t), k in zip(tr, f):
            self.assertEqual(where.setdefault(frozenset((h, t)), k), k)
        sizes = np.bincount([where[p] for p in where], minlength=3)
        self.assertLessEqual(sizes.max() - sizes.min(), 1)
        self.assertEqual(FO.assign_folds(tr, k=3, seed=42), f)

    def test_text_of_fold_k_has_no_pair_of_fold_k(self):
        tr = toy_train()
        order = sorted({x for h, _, t in tr for x in (h, t)})
        f = FO.assign_folds(tr, k=3, seed=42)
        for k in range(3):
            kept = FO.without_fold(tr, f, k)
            held = {frozenset((h, t)) for (h, _, t), fk in zip(tr, f) if fk == k}
            lists, _ = V.neighbour_lists(kept, order, PH, k=10 ** 6)
            self.assertEqual(C.listed_pairs(lists) & held, set())
            self.assertTrue(held)


class TestPoolAndCache(unittest.TestCase):
    def test_pool_weights_and_norm(self):
        vec = {"a": np.array([1.0, 0.0]), "b": np.array([0.0, 1.0])}
        v = E.pool([("a", 1), ("b", 3)], vec.__getitem__)
        w1, w3 = np.log(2), np.log(4)
        exp = np.array([w1, w3]) / np.linalg.norm([w1, w3])
        np.testing.assert_allclose(v, exp, rtol=1e-6)

    def test_pool_single_no_connection_segment(self):
        v = E.pool([("x", 0)], {"x": np.array([3.0, 4.0])}.__getitem__)
        np.testing.assert_allclose(v, [0.6, 0.8], rtol=1e-6)

    def test_cache_only_encodes_new_strings(self):
        calls = []

        def enc(strings):
            calls.append(list(strings))
            return np.stack([np.full(4, len(s), np.float32) for s in strings])

        with tempfile.TemporaryDirectory() as d:
            c = E.VectorCache(Path(d), dim=4)
            m1 = c.get(["aa", "b", "aa"], enc)
            c.save()
            c2 = E.VectorCache(Path(d), dim=4)
            m2 = c2.get(["b", "ccc"], enc)
        self.assertEqual(calls, [["aa", "b"], ["ccc"]])
        np.testing.assert_allclose(m1[:, 0], [2, 1, 2])
        np.testing.assert_allclose(m2[:, 0], [1, 3])


class TestFeatures(unittest.TestCase):
    def test_degrees_flags_and_pagerank(self):
        edges = [("a", "T", "b"), ("a", "T", "c"), ("b", "I", "c")]
        order = ["a", "b", "c", "d"]
        X, cols = F.graph_features(edges, order, PH, names(order))
        col = {c: i for i, c in enumerate(cols)}
        np.testing.assert_allclose(X[:, col["log1p_out"]], np.log1p([2, 1, 1, 0]))
        np.testing.assert_allclose(X[:, col["log1p_in"]], np.log1p([0, 2, 2, 0]))
        np.testing.assert_allclose(X[:, col["frac_T_out"]], [1, 0, 0, 0])
        np.testing.assert_allclose(X[:, col["frac_I_sym"]], [0, 0.5, 0.5, 0])
        np.testing.assert_allclose(X[:, col["no_edges"]], [0, 0, 0, 1])
        np.testing.assert_allclose(X[:, col["no_train_edges"]], [0, 0, 0, 1])
        np.testing.assert_allclose(X[:, col["core_number"]], [2, 2, 2, 0])
        np.testing.assert_allclose(X[:, col["clustering"]], [1, 1, 1, 0])
        self.assertAlmostEqual(np.exp(X[:, col["log_pagerank"]]).sum(), 1.0, places=6)

    def test_fold_version_flags_do_not_reveal_masked_endpoints(self):
        # review finding 1: in a fold version, a node whose only edges were removed must look exactly
        # like a node that never had train edges (only the no_name flag may differ)
        full = [("a", "T", "b"), ("c", "T", "d")]
        fold = [("a", "T", "b")]                       # c-d is the masked fold
        order = ["a", "b", "c", "d", "q"]               # q: only in valid/test
        X, cols = F.graph_features(fold, order, PH, names(order))
        col = {c: i for i, c in enumerate(cols)}
        zero = [2, 3, 4]
        for c in cols:
            if c != "no_name":
                self.assertEqual(len(set(X[zero, col[c]].tolist())), 1, c)
        np.testing.assert_allclose(X[:, col["no_train_edges"]], X[:, col["no_edges"]])

    def test_pagerank_matches_closed_form(self):
        # 2-cycle a<->b: symmetric, each 0.5
        pr = F.pagerank(2, np.array([0, 1]), np.array([1, 0]), np.ones(2))
        np.testing.assert_allclose(pr, [0.5, 0.5], atol=1e-9)

    def test_zscore_uses_full_stats_and_keeps_flags(self):
        cols = ["x", "no_edges"]
        full = np.array([[1.0, 0], [3.0, 1]])
        fold = np.array([[5.0, 1], [1.0, 0]])
        out = F.zscore({"full": full, "fold0": fold}, cols)
        np.testing.assert_allclose(out["full"][:, 0], [-1, 1])
        np.testing.assert_allclose(out["fold0"][:, 0], [3, -1])
        np.testing.assert_allclose(out["fold0"][:, 1], [1, 0])


class TestChecks(unittest.TestCase):
    def test_repool_mismatch_detects_stale_rows(self):
        vec = {"s1": np.array([1.0, 0.0]), "s2": np.array([0.0, 1.0])}
        texts = {"a": [("s1", 1)], "b": [("s2", 2)]}
        good = np.array([[1.0, 0.0], [0.0, 1.0]], np.float32)
        self.assertEqual(C.repool_mismatch(texts, ["a", "b"], good, vec.__getitem__, [0, 1]), 0)
        self.assertEqual(C.repool_mismatch(texts, ["a", "b"], good[::-1], vec.__getitem__, [0, 1]), 2)


    def test_auc(self):
        self.assertEqual(C.auc(np.array([3.0, 2.0]), np.array([1.0, 0.0])), 1.0)
        self.assertEqual(C.auc(np.array([1.0]), np.array([1.0])), 0.5)
        self.assertAlmostEqual(C.auc(np.array([1.0, 3.0]), np.array([2.0])), 0.5)

    def test_matched_negatives_same_type_and_bin(self):
        rng = np.random.default_rng(0)
        types = np.array([0, 0, 0, 1, 1, 1])
        dbin = np.array([0, 1, 1, 1, 1, 0])
        pos = np.array([[0, 1], [3, 4]])
        known = {(0, 1), (3, 4), (3, 2)}
        neg, fb = C.matched_negatives(pos, types, dbin, known, rng)
        self.assertEqual(neg[0], 2)          # only type-0/bin-1 node that is neither answer nor head
        self.assertEqual(neg[1], 5)          # type-1/bin-1 = {3 head, 4 answer} -> fallback to same type only
        self.assertEqual(fb, 1)

    def test_type_probe_handles_small_scale_unit_vectors(self):
        rng = np.random.default_rng(0)
        n, dim = 600, 768
        y = rng.integers(3, size=n)
        offs = rng.normal(size=(3, dim)) * 0.01
        X = rng.normal(size=(n, dim)) * 0.03 + offs[y] + 1.0      # unit-norm-like: large shared mean, tiny class signal
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        res = C.type_probe(X, [str(v) for v in y], min_count=20)
        self.assertGreater(res["accuracy"], 0.9)


if __name__ == "__main__":
    unittest.main()
