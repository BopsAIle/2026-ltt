"""Step 6: numeric graph features per node (one row per node, `order`).

Columns:
  log1p_out, log1p_in, log1p_deg     degree = unique incident triples (same graph as the text);
                                      a symmetric triple counts as out AND in for both endpoints
  frac_<rel>_<out|in|sym>            share of the node's triples in that (relation, direction) group
  n_nbr_types                        distinct node types among its neighbours
  log_pagerank                       PageRank (alpha 0.85) on the directed graph, symmetric edges both ways
  core_number, clustering            k-core and clustering coefficient on the undirected simple graph
  no_edges                           1 if the node has no edge in THIS graph version
  no_name                            1 if the node has no real name
  no_train_edges                     1 if the node has no edge in the train graph of THIS version
                                     (= no_edges; kept as the column the plan names)
Normalisation: z-score with the statistics of the `full` version, applied to every version;
binary flags stay 0/1.
"""
from __future__ import annotations

import collections

import networkx as nx
import numpy as np

from .verbalize import unique_edges

FLAGS = ("no_edges", "no_name", "no_train_edges")


def pagerank(n: int, src: np.ndarray, dst: np.ndarray, w: np.ndarray, alpha: float = 0.85,
             tol: float = 1e-12, max_iter: int = 500) -> np.ndarray:
    outw = np.bincount(src, weights=w, minlength=n)
    dangling = outw == 0
    x = np.full(n, 1.0 / n)
    coef = np.where(outw[src] > 0, w / np.where(outw[src] > 0, outw[src], 1), 0.0)
    for _ in range(max_iter):
        nx_ = alpha * np.bincount(dst, weights=x[src] * coef, minlength=n)
        nx_ += (alpha * x[dangling].sum() + 1 - alpha) / n
        if np.abs(nx_ - x).sum() < tol:
            return nx_
        x = nx_
    return x


def columns(phrases: dict) -> list[str]:
    cols = ["log1p_out", "log1p_in", "log1p_deg"]
    for r in sorted(phrases):
        cols += [f"frac_{r}_sym"] if "sym" in phrases[r] else [f"frac_{r}_out", f"frac_{r}_in"]
    return cols + ["n_nbr_types", "log_pagerank", "core_number", "clustering", *FLAGS]


def graph_features(edges, order, phrases, names) -> tuple[np.ndarray, list[str]]:
    cols = columns(phrases)
    ci = {c: i for i, c in enumerate(cols)}
    idx = {n: i for i, n in enumerate(order)}
    N = len(order)
    X = np.zeros((N, len(cols)), np.float64)
    ue = sorted(unique_edges(edges, phrases))
    out_d, in_d, deg = np.zeros(N), np.zeros(N), np.zeros(N)
    grp = collections.Counter()
    nbrs = collections.defaultdict(set)
    src, dst = [], []
    for h, r, t in ue:
        a, b = idx[h], idx[t]
        deg[a] += 1; deg[b] += 1
        nbrs[a].add(b); nbrs[b].add(a)
        if "sym" in phrases[r]:
            out_d[a] += 1; in_d[a] += 1; out_d[b] += 1; in_d[b] += 1
            grp[(a, f"frac_{r}_sym")] += 1; grp[(b, f"frac_{r}_sym")] += 1
            src += [a, b]; dst += [b, a]
        else:
            out_d[a] += 1; in_d[b] += 1
            grp[(a, f"frac_{r}_out")] += 1; grp[(b, f"frac_{r}_in")] += 1
            src.append(a); dst.append(b)
    X[:, ci["log1p_out"]] = np.log1p(out_d)
    X[:, ci["log1p_in"]] = np.log1p(in_d)
    X[:, ci["log1p_deg"]] = np.log1p(deg)
    for (a, c), v in grp.items():
        X[a, ci[c]] = v / deg[a]
    for a, s in nbrs.items():
        X[a, ci["n_nbr_types"]] = len({names[order[b]]["type"] for b in s})
    src, dst = np.array(src, np.int64), np.array(dst, np.int64)
    X[:, ci["log_pagerank"]] = np.log(pagerank(N, src, dst, np.ones(len(src))))
    G = nx.Graph()
    G.add_nodes_from(range(N))
    G.add_edges_from(zip(src.tolist(), dst.tolist()))
    core = nx.core_number(G)
    X[:, ci["core_number"]] = [core[i] for i in range(N)]
    if len(ue) <= 500_000:
        clus = nx.clustering(G)
        X[:, ci["clustering"]] = [clus[i] for i in range(N)]
    else:
        X[:, ci["clustering"]] = 0.0
    X[:, ci["no_edges"]] = deg == 0
    X[:, ci["no_name"]] = [bool(names[n].get("no_name")) for n in order]
    # computed on THIS version's edges: a full-train flag would mark the fold-k endpoints in fold k
    X[:, ci["no_train_edges"]] = deg == 0
    return X, cols


def zscore(versions: dict[str, np.ndarray], cols, ref: str = "full") -> dict[str, np.ndarray]:
    mu = versions[ref].mean(0)
    sd = versions[ref].std(0)
    sd[sd == 0] = 1.0
    keep = np.array([c in FLAGS for c in cols])
    out = {}
    for k, X in versions.items():
        Z = (X - mu) / sd
        Z[:, keep] = X[:, keep]
        out[k] = Z.astype(np.float32)
    return out
