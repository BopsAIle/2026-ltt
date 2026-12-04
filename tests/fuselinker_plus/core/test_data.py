"""Task 1 criteria (a)-(e) and Out-of-Fold checks on the real kegg50k and suppkg_v1 splits.

Run from ROOT with the DGL venv:
  FuseLinker2026/.venv/bin/python -m unittest discover -s tests/fuselinker_plus/core -t .
"""
import os
import pickle
import tempfile
import unittest
from collections import Counter

import numpy as np

from fuselinker_plus import data as D
from fuselinker_plus.fl_common import myutils

DATASETS = ("kegg50k", "suppkg_v1")
_CACHE = {}


def kg_of(name):
    if name not in _CACHE:
        _CACHE[name] = D.load_kg(name)
    return _CACHE[name]


class TestCountsAndOrder(unittest.TestCase):          # (a)
    def test_counts_and_order(self):
        for name in DATASETS:
            with self.subTest(dataset=name):
                kg = kg_of(name)
                manifest = D.read_manifest(kg.data_dir, embedding_tag="rich")
                self.assertEqual(kg.num_nodes, manifest["nodes"])
                self.assertEqual(kg.num_nodes, manifest["node_count"])
                for ver in ("full", "fold0", "fold1", "fold2"):
                    gt = D.graphtext_embedding_filename("pubmedbert", ver, "rich")
                    arr = np.load(os.path.join(kg.data_dir, gt), mmap_mode="r")
                    self.assertEqual(arr.shape, (kg.num_nodes, 768), gt)
                nm = D.name_embedding_filename("pubmedbert", "rich")
                arr_nm = np.load(os.path.join(kg.data_dir, nm), mmap_mode="r")
                self.assertEqual(arr_nm.shape, (kg.num_nodes, 768), nm)

                gte, gt_fname = D.load_graphtext_embedding(kg.data_dir, kg.num_nodes)
                nme, nm_fname = D.load_name_embedding(kg.data_dir, kg.num_nodes)
                self.assertEqual(gt_fname, "fp_graphtext_rich_pubmedbert_768_full.npy")
                self.assertEqual(nm_fname, "fp_name_rich_pubmedbert_768.npy")
                self.assertEqual(gte.dtype, np.float32)
                self.assertEqual(nme.dtype, np.float32)
                np.testing.assert_allclose(np.linalg.norm(nme[:100], axis=1), 1.0, atol=1e-3)
                np.testing.assert_allclose(np.linalg.norm(gte[:100], axis=1), 1.0, atol=1e-3)

                with open(os.path.join(kg.data_dir, "entity2index.pkl"), "rb") as f:
                    e2i = pickle.load(f)
                self.assertEqual(kg.kg.entity2index, e2i)


class TestSplitMd5(unittest.TestCase):                 # (b)
    def test_md5_matches_manifest(self):
        for name in DATASETS:
            with self.subTest(dataset=name):
                kg = kg_of(name)
                manifest = D.read_manifest(kg.data_dir, embedding_tag="rich")
                inputs = manifest["inputs"]
                for path in kg.split_files:
                    self.assertEqual(D.md5_file(path), inputs[os.path.basename(path)], path)


class TestSubgraphBatch(unittest.TestCase):            # (c)
    def test_mask_edges_hidden(self):
        for name in DATASETS:
            kg = kg_of(name)
            adj = myutils.get_adj(kg.num_nodes, kg.train_data)
            ppr = D.PPRAdjacency(kg.num_nodes, kg.train_data)
            np.random.seed(0)
            for it in range(5):
                with self.subTest(dataset=name, it=it):
                    b = D.generate_subgraph_batch(kg.train_data, 250, 0.5, kg.num_rels, adj, None, 20)
                    n_loc, R = len(b.uniq_v), kg.num_rels
                    # disjoint split covering all sampled edges
                    self.assertEqual(len(np.intersect1d(b.keep_ids, b.mask_ids)), 0)
                    self.assertEqual(len(b.keep_ids) + len(b.mask_ids), 250)
                    self.assertEqual(len(np.unique(b.keep_ids)), len(b.keep_ids))
                    # g_sub edges = keep edges + reverses, none of the mask edges
                    s, d = b.g_sub.edges()
                    g_edges = Counter(zip(s.tolist(), d.tolist(), b.edge_type.tolist()))
                    kept = Counter()
                    for h, r, t in b.edges[b.keep_ids].tolist():
                        kept[(h, t, r)] += 1
                        kept[(t, h, r + R)] += 1
                    self.assertEqual(g_edges, kept)
                    keep_set = {tuple(e) for e in b.edges[b.keep_ids].tolist()}
                    for h, r, t in b.edges[b.mask_ids].tolist():
                        if (h, r, t) in keep_set:          # duplicate triple in train
                            continue
                        self.assertNotIn((h, t, r), g_edges)
                        self.assertNotIn((t, h, r + R), g_edges)
                    # no masked pair left (either direction) in the PPR graph of this iteration
                    A = ppr.adjacency(b.masked_global_pairs)
                    ent = set(zip(*[x.tolist() for x in A.indices()]))
                    for u, v in b.masked_global_pairs.tolist():
                        if u != v:
                            self.assertNotIn((u, v), ent)
                            self.assertNotIn((v, u), ent)
                    # ... while every other train pair is still there
                    u_all, v_all = ppr.kept_pairs(b.masked_global_pairs)
                    self.assertEqual(len(u_all), len(ppr.pair_keys) - len(
                        np.intersect1d(ppr.pair_keys.numpy(), ppr.pair_key(b.masked_global_pairs).numpy())))
                    # L_DM negatives only use subgraph nodes; positives are all 250 edges
                    self.assertTrue((b.dm_samples[:, [0, 2]] < n_loc).all())
                    self.assertTrue((b.dm_samples[:, [0, 2]] >= 0).all())
                    np.testing.assert_array_equal(b.dm_samples[:250], b.edges)
                    self.assertEqual(b.dm_labels.sum(), 250)
                    # L_mask: positives = mask edges with their relation, negatives = fake class
                    m = len(b.mask_ids)
                    np.testing.assert_array_equal(b.mask_pairs[:m], b.edges[b.mask_ids][:, [0, 2]])
                    np.testing.assert_array_equal(b.mask_labels[:m], b.edges[b.mask_ids][:, 1])
                    self.assertTrue((b.mask_labels[m:] == R).all())
                    sampled_pairs = {(h, t) for h, _, t in b.edges.tolist()}
                    for h, t in b.mask_pairs[m:].tolist():
                        self.assertNotEqual(h, t)
                        self.assertNotIn((h, t), sampled_pairs)
                        self.assertNotIn((t, h), sampled_pairs)
                    # global ids of hidden edges
                    np.testing.assert_array_equal(
                        b.masked_global_pairs,
                        np.stack([b.uniq_v[b.edges[b.mask_ids][:, 0]], b.uniq_v[b.edges[b.mask_ids][:, 2]]], 1))

    def test_need_dm_false_skips_negatives(self):
        kg = kg_of("kegg50k")
        adj = myutils.get_adj(kg.num_nodes, kg.train_data)
        b = D.generate_subgraph_batch(
            kg.train_data, 250, 0.5, kg.num_rels, adj, None, 20, need_dm=False
        )
        self.assertEqual(len(b.dm_samples), 0)
        self.assertEqual(len(b.dm_labels), 0)
        self.assertGreater(len(b.mask_pairs), 0)

    def test_oof_subgraph_batch_strict_separation(self):
        kg = kg_of("kegg50k")
        oof_folds = D.build_oof_folds(kg)
        self.assertEqual(set(oof_folds.keys()), {0, 1, 2})
        np.random.seed(42)
        for k, fold_data in oof_folds.items():
            with self.subTest(fold=k):
                fold_pair_set = {
                    (min(int(h), int(t)), max(int(h), int(t)))
                    for h, _, t in fold_data.target_edges.tolist()
                    if h != t
                }
                ctx_triple_set = {tuple(e) for e in fold_data.context_edges.tolist()}
                fold_triple_set = {tuple(e) for e in fold_data.target_edges.tolist()}
                self.assertEqual(len(ctx_triple_set & fold_triple_set), 0)

                b = D.generate_oof_subgraph_batch(fold_data, 250, 0.5, kg.num_rels, 20)
                self.assertEqual(b.fold_id, k)
                # Every keep edge in g_sub must come from context_edges (G_k), never fold_k
                for h_l, r, t_l in b.edges[b.keep_ids].tolist():
                    triple_g = (int(b.uniq_v[h_l]), int(r), int(b.uniq_v[t_l]))
                    self.assertIn(triple_g, ctx_triple_set)
                    self.assertNotIn(triple_g, fold_triple_set)
                # Every mask edge must come from target_edges (fold_k)
                for h_l, r, t_l in b.edges[b.mask_ids].tolist():
                    triple_g = (int(b.uniq_v[h_l]), int(r), int(b.uniq_v[t_l]))
                    self.assertIn(triple_g, fold_triple_set)
                # PPR adjacency for fold_k has zero pairs from fold_k
                A = fold_data.ppr.adjacency()
                ent = set(zip(*[x.tolist() for x in A.indices()]))
                for u, v in fold_pair_set:
                    self.assertNotIn((u, v), ent)
                    self.assertNotIn((v, u), ent)


class TestEvalGraph(unittest.TestCase):                # (d)
    def test_eval_graph_is_train_only(self):
        for name in DATASETS:
            with self.subTest(dataset=name):
                kg = kg_of(name)
                g, rel, _ = D.build_train_graph(kg.num_nodes, kg.num_rels, kg.train_data)
                self.assertEqual(g.num_nodes(), kg.num_nodes)
                s, d = g.edges()
                got = Counter(zip(s.tolist(), rel.tolist(), d.tolist()))
                want = Counter()
                for h, r, t in kg.train_data.tolist():
                    want[(h, r, t)] += 1
                    want[(t, r + kg.num_rels, h)] += 1
                self.assertEqual(got, want)
                # no valid/test triple that is not also a train triple
                train_set = set(map(tuple, kg.train_data.tolist()))
                for h, r, t in np.concatenate([kg.valid_data, kg.test_data]).tolist():
                    if (h, r, t) not in train_set:
                        self.assertNotIn((h, r, t), got)
                # full PPR adjacency only has train pairs
                ppr = D.PPRAdjacency(kg.num_nodes, kg.train_data)
                pairs = {(min(h, t), max(h, t)) for h, _, t in kg.train_data.tolist() if h != t}
                self.assertEqual(len(ppr.pair_keys), len(pairs))


class TestEmbeddingErrors(unittest.TestCase):          # (e)
    def test_missing_and_wrong_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                D.load_name_embedding(tmp, 10)
            with self.assertRaises(FileNotFoundError):
                D.load_graphtext_embedding(tmp, 10, version="full")
            np.save(os.path.join(tmp, "fp_name_rich_pubmedbert_768.npy"), np.zeros((9, 768), np.float32))
            with self.assertRaises(ValueError):
                D.load_name_embedding(tmp, 10)
            np.save(os.path.join(tmp, "fp_graphtext_rich_pubmedbert_768_full.npy"), np.zeros((10, 200), np.float32))
            with self.assertRaises(ValueError):
                D.load_graphtext_embedding(tmp, 10)
            np.save(os.path.join(tmp, "fp_graphtext_rich_pubmedbert_768_fold1.npy"), np.zeros((10, 768), np.float32))
            arr, fname = D.load_graphtext_embedding(tmp, 10, version="fold1")
            self.assertEqual(fname, "fp_graphtext_rich_pubmedbert_768_fold1.npy")
            self.assertEqual(arr.shape, (10, 768))

    def test_train_script_fails_instead_of_random(self):
        from fuselinker_plus import train
        args = train.build_parser().parse_args(
            ["--data", "kegg50k", "--config", "B1", "--name_embedding_file", "does_not_exist.npy",
             "--iterations", "1", "--run_dir", tempfile.mkdtemp()])
        with self.assertRaises(FileNotFoundError):
            train.main(args)


if __name__ == "__main__":
    unittest.main()
