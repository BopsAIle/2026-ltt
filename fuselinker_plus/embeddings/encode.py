"""Step 5: PubMedBERT encoding (mean-pool over the attention mask, L2-normalised), md5-keyed vector cache,
and pooling of graph-text segments with weights w_r = log(1 + n_r).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .common import ROOT

ENCODERS = {
    # slug: HF id, architecture, inference dtype. Every encoder: masked mean-pool of the last hidden layer, L2.
    "pubmedbert": {"model": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext", "arch": "bert",
                   "dtype": "float16", "dim": 768},
    "bert": {"model": "google-bert/bert-base-uncased", "arch": "bert", "dtype": "float16", "dim": 768},
    # T5 activations overflow in fp16 (known NaN issue) -> fp32; encoder stack only
    "flant5": {"model": "google/flan-t5-base", "arch": "t5-encoder", "dtype": "float32", "dim": 768},
}
MODEL = ENCODERS["pubmedbert"]["model"]
DIM = 768
MAX_LEN = 128
BATCH = 512
CACHE_ROOT = ROOT / "fuselinker_plus" / "cache"
CACHE_DIR = CACHE_ROOT / "pubmedbert_768"


def cache_dir(slug: str) -> Path:
    return CACHE_ROOT / f"{slug}_{ENCODERS[slug]['dim']}"


def name_file(slug: str) -> str:
    return f"fp_name_{slug}_{ENCODERS[slug]['dim']}.npy"


def graphtext_file(slug: str, version: str) -> str:
    return f"fp_graphtext_{slug}_{ENCODERS[slug]['dim']}_{version}.npy"


def md5(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()


class Encoder:
    def __init__(self, slug: str = "pubmedbert", max_len: int = MAX_LEN, batch: int = BATCH, device: str = "cuda"):
        import torch
        from transformers import AutoModel, AutoTokenizer, T5EncoderModel
        cfg = ENCODERS[slug]
        self.torch, self.slug, self.dim = torch, slug, cfg["dim"]
        self.tok = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True)
        dtype = getattr(torch, cfg["dtype"]) if device != "cpu" else torch.float32
        cls = T5EncoderModel if cfg["arch"] == "t5-encoder" else AutoModel
        try:
            self.model = cls.from_pretrained(cfg["model"], local_files_only=True, torch_dtype=dtype).to(device).eval()
        except TypeError:
            self.model = cls.from_pretrained(cfg["model"], local_files_only=True, dtype=dtype).to(device).eval()
        self.max_len, self.batch, self.device = max_len, batch, device
        self.n_truncated = 0

    def __call__(self, strings: list[str]) -> np.ndarray:
        torch = self.torch
        out = np.zeros((len(strings), self.dim), np.float32)
        order = sorted(range(len(strings)), key=lambda i: len(strings[i]))     # length-bucketed batches
        with torch.inference_mode():
            for s in range(0, len(order), self.batch):
                idx = order[s:s + self.batch]
                batch = [strings[i] for i in idx]
                enc = self.tok(batch, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
                full = self.tok(batch, add_special_tokens=True)["input_ids"]
                self.n_truncated += sum(len(x) > self.max_len for x in full)
                enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
                h = self.model(**enc).last_hidden_state.float()
                m = enc["attention_mask"].unsqueeze(-1).float()
                v = (h * m).sum(1) / m.sum(1).clamp(min=1)
                if not torch.isfinite(v).all():
                    raise FloatingPointError(f"{self.slug}: non-finite embeddings")
                v = torch.nn.functional.normalize(v, dim=-1)
                out[idx] = v.cpu().numpy()
        return out


class VectorCache:
    """md5(string) -> vector, stored as keys.txt + vecs.npy (float16). Only unseen strings are encoded."""

    def __init__(self, path: Path = CACHE_DIR, dim: int = DIM):
        self.path, self.dim = Path(path), dim
        self.keys: list[str] = []
        self.vecs = np.zeros((0, dim), np.float16)
        if (self.path / "keys.txt").exists():
            self.keys = (self.path / "keys.txt").read_text().split()
            self.vecs = np.load(self.path / "vecs.npy")
            assert len(self.keys) == len(self.vecs), "cache keys/vecs mismatch"
        self.row = {k: i for i, k in enumerate(self.keys)}
        self.dirty = False

    def get(self, strings: list[str], encoder) -> np.ndarray:
        keys = [md5(s) for s in strings]
        new, seen = [], set()
        for s, k in zip(strings, keys):
            if k not in self.row and k not in seen:
                new.append(s); seen.add(k)
        if new:
            v = np.asarray(encoder(new), np.float32).astype(np.float16)
            for s in new:
                self.row[md5(s)] = len(self.keys); self.keys.append(md5(s))
            self.vecs = np.concatenate([self.vecs, v]) if len(self.vecs) else v
            self.dirty = True
        return self.vecs[[self.row[k] for k in keys]].astype(np.float32)

    def save(self) -> None:
        if not self.dirty:
            return
        self.path.mkdir(parents=True, exist_ok=True)
        np.save(self.path / "vecs.npy.tmp.npy", self.vecs)
        (self.path / "vecs.npy.tmp.npy").replace(self.path / "vecs.npy")
        (self.path / "keys.txt").write_text("\n".join(self.keys) + "\n")
        self.dirty = False


def pool(segments, vec_of) -> np.ndarray:
    """Weighted mean of segment vectors, w = log(1 + n_r), then L2-normalised.
    A node whose only segment has n_r = 0 ("No known connections") gets that segment's vector."""
    V = np.stack([np.asarray(vec_of(s), np.float64) for s, _ in segments])
    w = np.log1p(np.array([n for _, n in segments], np.float64))
    if w.sum() == 0:
        w = np.ones(len(segments))
    v = (w[:, None] * V).sum(0) / w.sum()
    return (v / max(np.linalg.norm(v), 1e-12)).astype(np.float32)


def pool_all(texts: dict, order, vec_of) -> np.ndarray:
    return np.stack([pool(texts[n], vec_of) for n in order])
