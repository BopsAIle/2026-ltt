"""Evaluate BioWordVec (NCBI PubMed+MIMIC-III d=200) on the shared N_cand=100 benchmark sets.

Streams or parses BioWordVec_PubMed_MIMICIII_d200.vec.bin, extracts only the words needed
for all 4 biomedical KGs into a compact cache (~30 MB), and evaluates zero-shot cosine
similarity ranking (both head->tail and head+relation->tail, plus full-entity reference).
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Set

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines_llm.common import (  # noqa: E402
    DATASETS,
    RESULTS_DIR,
    compute_ranking_metrics,
    load_candidate_set,
    load_entity_names,
    load_relation_phrases,
)

BIOWORDVEC_URL = (
    "https://ftp.ncbi.nlm.nih.gov/pub/lu/Suppl/BioSentVec/BioWordVec_PubMed_MIMICIII_d200.vec.bin"
)
CACHE_DIR = ROOT / "baselines_llm" / "cache"
VOCAB_CACHE = CACHE_DIR / "biowordvec_4kg_d200.npz"

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "to", "for", "with", "by", "as", "at", "from",
    "is", "are", "be", "or", "and", "that", "this", "it", "its", "has", "have",
}
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def tokenize_bio(text: str) -> List[str]:
    low = text.lower()
    raw = TOKEN_RE.findall(low)
    toks: List[str] = []
    for t in raw:
        toks.append(t)
        if "-" in t:
            for sub in t.split("-"):
                if sub:
                    toks.append(sub)
    return toks


def collect_needed_vocab(datasets: List[str]) -> Set[str]:
    vocab: Set[str] = set()
    for ds in datasets:
        for nm in load_entity_names(ds):
            vocab.update(tokenize_bio(nm))
        raw_rels, phrases = load_relation_phrases(ds)
        for p in phrases + raw_rels:
            vocab.update(tokenize_bio(p))
    return vocab


def extract_biowordvec_subset(bin_path: Path | None, needed: Set[str], out_npz: Path) -> Dict[str, np.ndarray]:
    """Read Word2Vec binary (.vec.bin) with fast 8MB chunked C-speed scanning."""
    t0 = time.time()
    if bin_path is not None and bin_path.exists():
        print(f"Parsing local BioWordVec binary: {bin_path}", flush=True)
        stream = open(bin_path, "rb")
    else:
        print(f"Streaming BioWordVec binary from NCBI FTP: {BIOWORDVEC_URL}", flush=True)
        req = urllib.request.Request(BIOWORDVEC_URL, headers={"User-Agent": "Mozilla/5.0"})
        stream = urllib.request.urlopen(req, timeout=120)

    found: Dict[str, np.ndarray] = {}
    CHUNK = 8 * 1024 * 1024
    try:
        header = stream.readline().decode("utf-8").strip().split()
        vocab_size, dim = int(header[0]), int(header[1])
        print(f"BioWordVec header: vocab_size={vocab_size:,}, dim={dim}, target_vocab={len(needed):,}", flush=True)
        vec_bytes = dim * 4

        buf = bytearray()
        pos = 0
        eof = False

        def refill():
            nonlocal buf, pos, eof
            if pos > 0:
                del buf[:pos]
                pos = 0
            chunk = stream.read(CHUNK)
            if not chunk:
                eof = True
            else:
                buf.extend(chunk)

        for idx in range(vocab_size):
            while True:
                sp = buf.find(b" ", pos)
                if sp != -1:
                    break
                if eof:
                    raise EOFError(f"Unexpected EOF at word {idx}/{vocab_size}")
                refill()

            raw_word = bytes(buf[pos:sp])
            pos = sp + 1
            while len(buf) - pos < vec_bytes:
                if eof:
                    raise EOFError(f"Short vector read at {idx}")
                refill()

            word = raw_word.lstrip(b"\r\n").decode("utf-8", errors="ignore").lower()
            if word in needed and word not in found:
                v = np.frombuffer(buf, dtype=np.float32, count=dim, offset=pos).copy()
                found[word] = v
            pos += vec_bytes
            if pos < len(buf) and buf[pos] == 10:  # optional '\n'
                pos += 1

            if (idx + 1) % 2_000_000 == 0:
                print(
                    f"  scanned {idx+1:,}/{vocab_size:,} words | matched={len(found):,} ({time.time()-t0:.1f}s)",
                    flush=True,
                )
    finally:
        stream.close()

    words_arr = np.array(list(found.keys()), dtype=object)
    vecs_arr = np.stack([found[w] for w in words_arr], axis=0).astype(np.float32)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, words=words_arr, vecs=vecs_arr)
    print(f"Saved BioWordVec subset: {len(words_arr):,}/{len(needed):,} matched -> {out_npz} ({time.time()-t0:.1f}s)", flush=True)
    return found


def load_biowordvec_subset(datasets: List[str], bin_path: Path | None) -> Dict[str, np.ndarray]:
    if VOCAB_CACHE.exists():
        d = np.load(VOCAB_CACHE, allow_pickle=True)
        return {str(w): v for w, v in zip(d["words"], d["vecs"])}
    needed = collect_needed_vocab(datasets)
    return extract_biowordvec_subset(bin_path, needed, VOCAB_CACHE)


def embed_texts(texts: List[str], w2v: Dict[str, np.ndarray], dim: int = 200) -> tuple[np.ndarray, float]:
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    hit = 0
    for i, txt in enumerate(texts):
        toks = tokenize_bio(txt)
        vecs = [w2v[t] for t in toks if t in w2v and t not in STOPWORDS]
        if not vecs:
            vecs = [w2v[t] for t in toks if t in w2v]
        if vecs:
            v = np.mean(vecs, axis=0)
            n = float(np.linalg.norm(v))
            if n > 1e-12:
                mat[i] = v / n
            hit += 1
    return mat, hit / max(len(texts), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--bin_path", default="", help="Optional local path to BioWordVec_PubMed_MIMICIII_d200.vec.bin")
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()]
    bin_p = Path(args.bin_path) if args.bin_path else None
    w2v = load_biowordvec_subset(ds_list, bin_p)
    dim = next(iter(w2v.values())).shape[0]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_ht: dict = {}
    out_hrt: dict = {}

    for ds in ds_list:
        t0 = time.time()
        names = load_entity_names(ds)
        _, rel_phrases = load_relation_phrases(ds)
        ent_emb, ent_cov = embed_texts(names, w2v, dim=dim)
        rel_emb, _ = embed_texts(rel_phrases, w2v, dim=dim)

        cset = load_candidate_set(ds)
        triples = cset["triples"]
        cands = cset["candidates"]
        gt_pos = cset["gt_pos"]

        h_emb = ent_emb[triples[:, 0]]           # (Q, d)
        r_emb = rel_emb[triples[:, 1]]           # (Q, d)
        hr_emb = h_emb + 0.5 * r_emb
        hr_norm = np.linalg.norm(hr_emb, axis=1, keepdims=True)
        hr_emb = np.where(hr_norm > 1e-12, hr_emb / np.maximum(hr_norm, 1e-12), h_emb)

        cand_emb = ent_emb[cands]                # (Q, K, d)
        scores_ht = np.einsum("qd,qkd->qk", h_emb, cand_emb)
        scores_hrt = np.einsum("qd,qkd->qk", hr_emb, cand_emb)

        m_ht = compute_ranking_metrics(scores_ht, gt_pos)
        ranks_ht = m_ht.pop("ranks")
        m_ht.update({"dataset": ds, "model": "BioWordVec (cos h,t)", "entity_coverage": round(ent_cov, 4), "elapsed_sec": round(time.time() - t0, 2)})

        m_hrt = compute_ranking_metrics(scores_hrt, gt_pos)
        ranks_hrt = m_hrt.pop("ranks")
        m_hrt.update({"dataset": ds, "model": "BioWordVec (cos h+r,t)", "entity_coverage": round(ent_cov, 4), "elapsed_sec": round(time.time() - t0, 2)})

        out_ht[ds] = m_ht
        out_hrt[ds] = m_hrt
        np.save(RESULTS_DIR / f"biowordvec_ht_{ds}_ranks.npy", ranks_ht)
        np.save(RESULTS_DIR / f"biowordvec_hrt_{ds}_ranks.npy", ranks_hrt)

        print(
            f"[BioWordVec h,t  ] {ds:18s} cov={ent_cov:.3f} | MRR={m_ht['MRR']:.4f} "
            f"H@1={m_ht['Hits@1']:.4f} H@3={m_ht['Hits@3']:.4f} H@10={m_ht['Hits@10']:.4f} MR={m_ht['MR']:.2f}"
        )
        print(
            f"[BioWordVec h+r,t] {ds:18s} cov={ent_cov:.3f} | MRR={m_hrt['MRR']:.4f} "
            f"H@1={m_hrt['Hits@1']:.4f} H@3={m_hrt['Hits@3']:.4f} H@10={m_hrt['Hits@10']:.4f} MR={m_hrt['MR']:.2f}"
        )

    (RESULTS_DIR / "results_biowordvec.json").write_text(
        json.dumps({"cos_ht": out_ht, "cos_hrt": out_hrt}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
