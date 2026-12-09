"""Task 1 - data, embeddings, subgraph sampling, out-of-fold splits and PPR adjacency.

Nothing in this module writes to a dataset directory.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from fuselinker_plus.fl_common import Data, myutils, resolve_data_dir

EMBEDDING_DIM = 768
ENCODERS = ("pubmedbert", "bert", "flant5")
DEFAULT_EMBEDDING_TAG = "rich"
N_FOLDS = 3


# --------------------------------------------------------------------------
# Triples & Manifest
# --------------------------------------------------------------------------
def split_paths(data_dir):
    """train/valid/test paths; Kegg50k uses .txt, the others .tsv."""
    for ext in ("tsv", "txt"):
        paths = [os.path.join(data_dir, f"{s}.{ext}") for s in ("train", "valid", "test")]
        if all(os.path.isfile(p) for p in paths):
            return paths
    raise FileNotFoundError(f"No train/valid/test .tsv or .txt in {data_dir}")


def md5_file(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class KGData:
    name: str
    data_dir: str
    split_files: list
    kg: Data
    num_nodes: int
    num_rels: int
    train_data: np.ndarray
    valid_data: np.ndarray
    test_data: np.ndarray
    total_data: np.ndarray           # train + valid + test (for filtering)
    train_degree: np.ndarray         # incident train triples per node
    train_nodes: np.ndarray = field(repr=False, default=None)   # bool [N]
    valid_nodes: np.ndarray = field(repr=False, default=None)   # int64 unique nodes in valid


_KG_MEM_CACHE = {}


class _FastKG:
    """Drop-in fast replacement for `Data(graph, train, valid, test)` when triples exceed 100k rows.
    Produces the exact same first-appearance `entity2index`, `relation2index`, and int64 arrays
    without calling `DataFrame.iterrows()` (2s instead of 400s on PrimeKG).
    """

    def __init__(self, train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame):
        self.df_train = train
        self.df_valid = valid
        self.df_test = test
        self.df_graph = pd.concat([train, valid, test])

        e2i: dict = {}
        i2e: dict = {}
        r2i: dict = {}
        i2r: dict = {}
        eid = 0
        rid = 0

        for df in (train, valid, test):
            for h, r, t in zip(df[0].tolist(), df[1].tolist(), df[2].tolist()):
                if h not in e2i:
                    e2i[h] = eid
                    i2e[eid] = h
                    eid += 1
                if t not in e2i:
                    e2i[t] = eid
                    i2e[eid] = t
                    eid += 1
                rk = ("head", r, "tail")
                if rk not in r2i:
                    r2i[rk] = rid
                    i2r[rid] = rk
                    rid += 1

        self.entity2index = e2i
        self.index2entity = i2e
        self.relation2index = r2i
        self.index2relation = i2r

        def _encode(df: pd.DataFrame) -> np.ndarray:
            h_idx = [e2i[x] for x in df[0].tolist()]
            r_idx = [r2i[("head", x, "tail")] for x in df[1].tolist()]
            t_idx = [e2i[x] for x in df[2].tolist()]
            return np.column_stack([h_idx, r_idx, t_idx]).astype(np.int64)

        self.train_data = _encode(train)
        self.valid_data = _encode(valid)
        self.test_data = _encode(test)
        self.total_data = np.concatenate([self.train_data, self.valid_data, self.test_data], axis=0)
        self.num_nodes = len(e2i)
        self.num_rels = len(r2i)
        self.num_edges = len(self.total_data)

    def get_stats(self):
        return self.num_nodes, self.num_rels, self.num_edges


def load_kg(data):
    """Read the split exactly like train_base.py and index it with the original `Data`."""
    data_dir = resolve_data_dir(data)
    if data_dir in _KG_MEM_CACHE:
        return _KG_MEM_CACHE[data_dir]
    train_p, valid_p, test_p = split_paths(data_dir)
    train = pd.read_csv(train_p, sep="\t", header=None, low_memory=False)
    valid = pd.read_csv(valid_p, sep="\t", header=None, low_memory=False)
    test = pd.read_csv(test_p, sep="\t", header=None, low_memory=False)
    if len(train) + len(valid) + len(test) > 200_000:
        kg = _FastKG(train, valid, test)
    else:
        graph = pd.concat([train, valid, test])
        kg = Data(graph, train, valid, test)
    num_nodes, num_rels, _ = kg.get_stats()
    train_data = kg.train_data.astype(np.int64)
    valid_data = kg.valid_data.astype(np.int64)
    test_data = kg.test_data.astype(np.int64)
    deg = train_degrees(train_data, num_nodes)
    valid_nodes = np.unique(valid_data[:, [0, 2]]).astype(np.int64)
    res = KGData(
        name=os.path.basename(os.path.normpath(data_dir)),
        data_dir=data_dir,
        split_files=[train_p, valid_p, test_p],
        kg=kg,
        num_nodes=num_nodes,
        num_rels=num_rels,
        train_data=train_data,
        valid_data=valid_data,
        test_data=test_data,
        total_data=kg.total_data.astype(np.int64),
        train_degree=deg,
        train_nodes=deg > 0,
        valid_nodes=valid_nodes,
    )
    _KG_MEM_CACHE[data_dir] = res
    return res


def train_degrees(train_data, num_nodes):
    """deg_v = number of train triples incident to v (= in-degree of myutils.build_graph)."""
    return np.bincount(
        np.concatenate([train_data[:, 0], train_data[:, 2]]), minlength=num_nodes
    ).astype(np.int64)


def read_manifest(data_dir, embedding_tag=DEFAULT_EMBEDDING_TAG):
    """Read fp_manifest_rich.json (or fp_manifest.json) and normalize key aliases."""
    fname = f"fp_manifest_{embedding_tag}.json" if embedding_tag else "fp_manifest.json"
    path = os.path.join(data_dir, fname)
    if not os.path.isfile(path) and embedding_tag:
        path = os.path.join(data_dir, "fp_manifest.json")
    with open(path) as f:
        manifest = json.load(f)
    # Provide unified aliases so both `nodes`/`node_count` and `inputs`/`inputs_md5` work
    if "node_count" in manifest and "nodes" not in manifest:
        manifest["nodes"] = manifest["node_count"]
    elif "nodes" in manifest and "node_count" not in manifest:
        manifest["node_count"] = manifest["nodes"]
    if "inputs_md5" in manifest and "inputs" not in manifest:
        inputs = dict(manifest["inputs_md5"])
        for split_name in ("train", "valid", "test"):
            if split_name in inputs:
                inputs[f"{split_name}.txt"] = inputs[split_name]
                inputs[f"{split_name}.tsv"] = inputs[split_name]
        manifest["inputs"] = inputs
    return manifest


# --------------------------------------------------------------------------
# The two embeddings (name, graph-text) — default tag is 'rich'
# --------------------------------------------------------------------------
def _tag(embedding_tag):
    return f"{embedding_tag}_" if embedding_tag else ""


def name_embedding_filename(encoder="pubmedbert", embedding_tag=DEFAULT_EMBEDDING_TAG):
    return f"fp_name_{_tag(embedding_tag)}{encoder}_{EMBEDDING_DIM}.npy"


def graphtext_embedding_filename(
    encoder="pubmedbert", version="full", embedding_tag=DEFAULT_EMBEDDING_TAG
):
    """version: 'full' (all train edges) or 'fold0'/'fold1'/'fold2' (out-of-fold)."""
    if version != "full" and not (version.startswith("fold") and version[4:].isdigit()):
        raise ValueError(f"Unknown graph-text version {version!r}")
    return f"fp_graphtext_{_tag(embedding_tag)}{encoder}_{EMBEDDING_DIM}_{version}.npy"


def load_embedding(path, num_nodes, dim=EMBEDDING_DIM):
    """Load an N x D float32 table (D=768 by default, or any D>0 when dim=None)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Embedding file not found: {path}")
    arr = np.load(path)
    if arr.ndim != 2 or arr.shape[0] != num_nodes or (dim is not None and arr.shape[1] != dim) or arr.shape[1] <= 0:
        exp_dim = dim if dim is not None else "*"
        raise ValueError(
            f"Embedding {path} has shape {arr.shape}, expected ({num_nodes}, {exp_dim})"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"Embedding {path} contains NaN/inf")
    return arr.astype(np.float32, copy=False)


def load_name_embedding(
    data_dir, num_nodes, encoder="pubmedbert", filename=None, embedding_tag=DEFAULT_EMBEDDING_TAG
):
    filename = filename or name_embedding_filename(encoder, embedding_tag)
    return load_embedding(os.path.join(data_dir, filename), num_nodes), filename


def load_graphtext_embedding(
    data_dir,
    num_nodes,
    encoder="pubmedbert",
    version="full",
    filename=None,
    embedding_tag=DEFAULT_EMBEDDING_TAG,
    dim=EMBEDDING_DIM,
):
    filename = filename or graphtext_embedding_filename(encoder, version, embedding_tag)
    return load_embedding(os.path.join(data_dir, filename), num_nodes, dim=dim), filename


def load_all_fold_graphtext_embeddings(
    data_dir, num_nodes, encoder="pubmedbert", embedding_tag=DEFAULT_EMBEDDING_TAG, n_folds=N_FOLDS
):
    """Load fold0..fold{n_folds-1} graph-text embeddings for Out-of-Fold training."""
    tables = {}
    filenames = {}
    for k in range(n_folds):
        ver = f"fold{k}"
        arr, fname = load_graphtext_embedding(
            data_dir, num_nodes, encoder=encoder, version=ver, embedding_tag=embedding_tag
        )
        tables[k] = arr
        filenames[k] = fname
    return tables, filenames


# --------------------------------------------------------------------------
# Out-of-Fold (OOF) structure
# --------------------------------------------------------------------------
@dataclass
class OOFFoldData:
    fold_id: int
    target_edges: np.ndarray         # edges in fold_k (to be predicted; hidden from fold_k text)
    context_edges: np.ndarray        # G_k = train \ fold_k (message passing only)
    context_adj_list: list
    context_degrees: torch.Tensor
    ppr: PPRAdjacency
    node_to_context_edge_ids: dict   # global node id -> array of row indices in context_edges


def load_folds(data_dir, num_train_edges=None):
    """Load fold assignment [E_train] from fp_folds.tsv."""
    path = os.path.join(data_dir, "fp_folds.tsv")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Fold file not found: {path}")
    df = pd.read_csv(path, sep="\t")
    folds = df["fold"].to_numpy(dtype=np.int64)
    if num_train_edges is not None and len(folds) != num_train_edges:
        raise ValueError(f"fp_folds.tsv has {len(folds)} rows, expected {num_train_edges}")
    return folds


def build_oof_folds(kg: KGData, device="cpu", n_folds=N_FOLDS):
    """Build per-fold (target=fold_k, context=train\\fold_k) structures for Out-of-Fold training."""
    folds = load_folds(kg.data_dir, len(kg.train_data))
    out = {}
    for k in range(n_folds):
        is_fold = folds == k
        target_edges = kg.train_data[is_fold]
        context_edges = kg.train_data[~is_fold]
        adj_list = myutils.get_adj(kg.num_nodes, context_edges)
        deg = train_degrees(context_edges, kg.num_nodes)
        deg_t = torch.from_numpy(deg).float().view(-1, 1)
        ppr = PPRAdjacency(kg.num_nodes, context_edges, device=device)

        node_to_ctx = {}
        for idx, (h, _, t) in enumerate(context_edges.tolist()):
            node_to_ctx.setdefault(h, []).append(idx)
            node_to_ctx.setdefault(t, []).append(idx)
        node_to_ctx = {u: np.asarray(ix, dtype=np.int64) for u, ix in node_to_ctx.items()}

        out[k] = OOFFoldData(
            fold_id=k,
            target_edges=target_edges,
            context_edges=context_edges,
            context_adj_list=adj_list,
            context_degrees=deg_t,
            ppr=ppr,
            node_to_context_edge_ids=node_to_ctx,
        )
    return out


# --------------------------------------------------------------------------
# Subgraph sampling (train)
# --------------------------------------------------------------------------
@dataclass
class SubgraphBatch:
    g_sub: object                    # DGL graph on |uniq_v| nodes, keep edges + reverses
    uniq_v: np.ndarray               # local id -> global id
    edge_type: np.ndarray            # relation id per g_sub edge (r or r + num_rels)
    node_norm: np.ndarray            # 1 / in-degree in g_sub
    edges: np.ndarray                # [B, 3] all sampled edges, local ids
    keep_ids: np.ndarray             # rows of `edges` put into g_sub
    mask_ids: np.ndarray             # rows of `edges` hidden from g_sub
    dm_samples: np.ndarray           # [P * (1 + neg), 3] L_DM positives then negatives (local ids)
    dm_labels: np.ndarray            # [P * (1 + neg)] float 1/0
    mask_pairs: np.ndarray           # [M + M_neg, 2] local (h, t) pairs for L_mask
    mask_labels: np.ndarray          # [M + M_neg] relation id (0..R-1) or R for fake
    masked_global_pairs: np.ndarray  # [M, 2] global ids of the hidden edges (for PPR)
    fold_id: int = -1                # -1 for 'full', 0..2 for out-of-fold


def _sample_edge_ids(train_data, sample_size, adj_list, degrees, sampler):
    if sampler == "uniform":
        return myutils.sample_edge_uniform(len(train_data), sample_size)
    if sampler == "neighbor":
        return myutils.sample_edge_neighborhood(adj_list, degrees, len(train_data), sample_size)
    raise ValueError("Sampler type must be either 'uniform' or 'neighbor'.")


def sample_mask_negatives(num_local, edge_pairs, num_neg, rng=np.random):
    """Random local (h, t) pairs, h != t, that are not a sampled edge in either direction."""
    if num_neg <= 0 or num_local < 2:
        return np.zeros((0, 2), dtype=np.int64)
    forbidden = set(map(tuple, edge_pairs.tolist())) | set(
        map(tuple, edge_pairs[:, ::-1].tolist())
    )
    out, seen = [], set()
    trials, max_trials = 0, max(num_neg * 20, num_neg + 100)
    while len(out) < num_neg and trials < max_trials:
        trials += 1
        h, t = int(rng.randint(num_local)), int(rng.randint(num_local))
        if h == t or (h, t) in forbidden or (h, t) in seen:
            continue
        seen.add((h, t))
        out.append((h, t))
    return np.asarray(out, dtype=np.int64).reshape(-1, 2)


def generate_subgraph_batch(
    train_data,
    sample_size,
    split_size,
    num_rels,
    adj_list,
    degrees,
    negative_rate,
    sampler="uniform",
    mask_neg_ratio=1.0,
    need_dm=True,
):
    """Like myutils.generate_sampled_graph_and_labels, but with a disjoint keep/mask split.

    - L_DM: when `need_dm=True`, positives = all `sample_size` sampled edges, `negative_rate`
      negatives each, corrupted head/tail drawn from the subgraph nodes (myutils.negative_sampling).
      When `need_dm=False` (Stage 1B), skips generating 20 negatives per edge to save compute.
    - g_sub: only `keep_ids` (int(sample_size * split_size) edges, permutation -> no repeats).
    - L_mask: positives = `mask_ids` (label = relation), negatives = random subgraph pairs
      that are not sampled edges (label = num_rels, the fake class).
    """
    edge_ids = _sample_edge_ids(train_data, sample_size, adj_list, degrees, sampler)
    sampled = train_data[edge_ids]
    src, rel, dst = sampled.transpose()
    uniq_v, inv = np.unique([src, dst], return_inverse=True)
    src_l, dst_l = np.reshape(inv, (2, -1))
    edges = np.stack([src_l, rel, dst_l]).transpose().astype(np.int64)

    if need_dm and negative_rate > 0:
        dm_samples, dm_labels = myutils.negative_sampling(edges, len(uniq_v), negative_rate)
        dm_samples = dm_samples.astype(np.int64)
    else:
        dm_samples = np.zeros((0, 3), dtype=np.int64)
        dm_labels = np.zeros((0,), dtype=np.float32)

    n = len(edges)
    n_keep = int(n * split_size)
    perm = np.random.permutation(n)
    keep_ids, mask_ids = np.sort(perm[:n_keep]), np.sort(perm[n_keep:])

    k = edges[keep_ids]
    g_sub, edge_type, node_norm = myutils.build_graph_from_triples(
        len(uniq_v), num_rels, (k[:, 0], k[:, 1], k[:, 2])
    )

    m = edges[mask_ids]
    n_neg = int(round(len(m) * mask_neg_ratio))
    neg_pairs = sample_mask_negatives(len(uniq_v), edges[:, [0, 2]], n_neg)
    mask_pairs = np.concatenate([m[:, [0, 2]], neg_pairs]).astype(np.int64)
    mask_labels = np.concatenate([m[:, 1], np.full(len(neg_pairs), num_rels)]).astype(np.int64)

    masked_global_pairs = np.stack([uniq_v[m[:, 0]], uniq_v[m[:, 2]]], axis=1).astype(np.int64)
    return SubgraphBatch(
        g_sub=g_sub,
        uniq_v=uniq_v.astype(np.int64),
        edge_type=edge_type,
        node_norm=node_norm,
        edges=edges,
        keep_ids=keep_ids,
        mask_ids=mask_ids,
        dm_samples=dm_samples,
        dm_labels=dm_labels,
        mask_pairs=mask_pairs,
        mask_labels=mask_labels,
        masked_global_pairs=masked_global_pairs,
        fold_id=-1,
    )


def generate_oof_subgraph_batch(
    oof_fold: OOFFoldData,
    sample_size,
    split_size,
    num_rels,
    negative_rate,
    mask_neg_ratio=1.0,
    need_dm=True,
):
    """Out-of-Fold subgraph batch for fold k:

    - Target edges (to predict in L_mask and L_DM) are sampled strictly from `oof_fold.target_edges`
      (which are in fold_k and completely absent from the fold_k graph-text table).
    - Message-passing edges (`keep_ids` in `g_sub`) are sampled strictly from `oof_fold.context_edges`
      (G_k = train \\ fold_k), prioritizing context edges incident to the target nodes so R-GCN can
      propagate context into them without any leakage of fold_k edges.
    """
    n_keep = int(sample_size * split_size)
    n_target = sample_size - n_keep

    target_pool = oof_fold.target_edges
    target_idx = np.random.choice(len(target_pool), size=min(n_target, len(target_pool)), replace=False)
    target_global = target_pool[target_idx]

    # Collect context edges from G_k incident to target nodes
    target_nodes = np.unique(target_global[:, [0, 2]])
    incident_lists = [
        oof_fold.node_to_context_edge_ids[u]
        for u in target_nodes.tolist()
        if u in oof_fold.node_to_context_edge_ids
    ]
    if incident_lists:
        cand_ctx = np.unique(np.concatenate(incident_lists))
    else:
        cand_ctx = np.empty((0,), dtype=np.int64)

    ctx_pool = oof_fold.context_edges
    if len(cand_ctx) >= n_keep:
        keep_ctx_idx = np.random.choice(cand_ctx, size=n_keep, replace=False)
    else:
        rem = n_keep - len(cand_ctx)
        all_idx = np.arange(len(ctx_pool), dtype=np.int64)
        rest = np.setdiff1d(all_idx, cand_ctx, assume_unique=True)
        extra = np.random.choice(rest, size=min(rem, len(rest)), replace=False)
        keep_ctx_idx = np.concatenate([cand_ctx, extra])

    keep_global = ctx_pool[keep_ctx_idx]
    sampled = np.concatenate([keep_global, target_global], axis=0)
    src, rel, dst = sampled.transpose()
    uniq_v, inv = np.unique([src, dst], return_inverse=True)
    src_l, dst_l = np.reshape(inv, (2, -1))
    edges = np.stack([src_l, rel, dst_l]).transpose().astype(np.int64)

    keep_ids = np.arange(len(keep_global), dtype=np.int64)
    mask_ids = np.arange(len(keep_global), len(edges), dtype=np.int64)

    k_edges = edges[keep_ids]
    g_sub, edge_type, node_norm = myutils.build_graph_from_triples(
        len(uniq_v), num_rels, (k_edges[:, 0], k_edges[:, 1], k_edges[:, 2])
    )

    m_edges = edges[mask_ids]
    if need_dm and negative_rate > 0:
        # In OOF mode, positive edges for L_DM are strictly the target edges from fold_k
        dm_samples, dm_labels = myutils.negative_sampling(m_edges, len(uniq_v), negative_rate)
        dm_samples = dm_samples.astype(np.int64)
    else:
        dm_samples = np.zeros((0, 3), dtype=np.int64)
        dm_labels = np.zeros((0,), dtype=np.float32)

    n_neg = int(round(len(m_edges) * mask_neg_ratio))
    neg_pairs = sample_mask_negatives(len(uniq_v), edges[:, [0, 2]], n_neg)
    mask_pairs = np.concatenate([m_edges[:, [0, 2]], neg_pairs]).astype(np.int64)
    mask_labels = np.concatenate([m_edges[:, 1], np.full(len(neg_pairs), num_rels)]).astype(np.int64)

    masked_global_pairs = np.stack(
        [uniq_v[m_edges[:, 0]], uniq_v[m_edges[:, 2]]], axis=1
    ).astype(np.int64)
    return SubgraphBatch(
        g_sub=g_sub,
        uniq_v=uniq_v.astype(np.int64),
        edge_type=edge_type,
        node_norm=node_norm,
        edges=edges,
        keep_ids=keep_ids,
        mask_ids=mask_ids,
        dm_samples=dm_samples,
        dm_labels=dm_labels,
        mask_pairs=mask_pairs,
        mask_labels=mask_labels,
        masked_global_pairs=masked_global_pairs,
        fold_id=oof_fold.fold_id,
    )


def sample_node_batch(num_nodes, batch_size=512, rng=np.random):
    """Sample a random batch of unique global node IDs (covers isolated degree-0 nodes in Stage 1A)."""
    size = min(int(batch_size), int(num_nodes))
    return rng.choice(num_nodes, size=size, replace=False).astype(np.int64)


def build_train_graph(num_nodes, num_rels, train_data):
    """Full train graph for evaluation: N nodes, train triples + reverses only."""
    g, rel, norm = myutils.build_graph(num_nodes, num_rels, train_data)
    edge_norm = myutils.node_norm_2_edge_norm(g, torch.from_numpy(norm).view(-1, 1))
    return g, torch.from_numpy(rel), edge_norm


# --------------------------------------------------------------------------
# PPR adjacency  Â = D^-1/2 (A + I) D^-1/2  on the global train graph
# --------------------------------------------------------------------------
class PPRAdjacency:
    """Undirected, relation-agnostic, binary train adjacency with optional pair removal."""

    def __init__(self, num_nodes, train_data, device="cpu"):
        self.num_nodes = int(num_nodes)
        self.device = torch.device(device)
        h, t = train_data[:, 0].astype(np.int64), train_data[:, 2].astype(np.int64)
        off = h != t                                   # A has no self-loops; +I adds them
        u, v = np.minimum(h[off], t[off]), np.maximum(h[off], t[off])
        keys = np.unique(u * self.num_nodes + v)
        self.pair_keys = torch.from_numpy(keys).to(self.device)
        self.u = self.pair_keys // self.num_nodes
        self.v = self.pair_keys % self.num_nodes
        self._cached_base = None

    def pair_key(self, pairs):
        pairs = torch.as_tensor(pairs, dtype=torch.long, device=self.device).reshape(-1, 2)
        a, b = torch.minimum(pairs[:, 0], pairs[:, 1]), torch.maximum(pairs[:, 0], pairs[:, 1])
        return a * self.num_nodes + b

    def kept_pairs(self, exclude_pairs=None):
        if exclude_pairs is None or len(exclude_pairs) == 0:
            return self.u, self.v
        keep = ~torch.isin(self.pair_keys, self.pair_key(exclude_pairs))
        return self.u[keep], self.v[keep]

    def adjacency(self, exclude_pairs=None):
        """Sparse COO Â without the (u, v) and (v, u) entries of `exclude_pairs`."""
        no_exclude = exclude_pairs is None or len(exclude_pairs) == 0
        if no_exclude and self._cached_base is not None:
            return self._cached_base
        u, v = self.kept_pairs(exclude_pairs)
        n = self.num_nodes
        loops = torch.arange(n, device=self.device)
        rows = torch.cat([u, v, loops])
        cols = torch.cat([v, u, loops])
        deg = torch.bincount(rows, minlength=n).float()
        dinv = deg.pow(-0.5)
        vals = dinv[rows] * dinv[cols]
        adj = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, (n, n)).coalesce()
        if no_exclude:
            self._cached_base = adj
        return adj
