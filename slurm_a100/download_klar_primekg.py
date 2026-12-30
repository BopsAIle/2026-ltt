#!/usr/bin/env python3
"""Download & verify the 4 files in klar/data/primekg/pro_data/ needed for P0.4 KLaR PrimeKG.

Uses direct `drive.usercontent.google.com/download?id=<ID>&export=download&confirm=t` via curl
(avoids gdown cookie-file race conditions and supports resume + exact Content-Length verification).
"""
from __future__ import annotations

import concurrent.futures
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/data2/cmdir/home/anhnv01/ltt/2026-ltt")
PRO_DIR = ROOT / "klar" / "data" / "primekg" / "pro_data"
DONE_DIR = ROOT / "slurm_a100" / "done"
DGL_PYTHON = "/data2/cmdir/home/anhnv01/nmt/envs/dgl/bin/python"

FILES = [
    ("1TE05TIqIDWRLVAqjvUE2dE-GtNR_Rehj", "train_triples.pt"),
    ("1FguNTyL74azF8qR4RUAWfxmvsowZ8lSO", "text_emb_pubmedbert.pt"),
    ("1Kc5PHFu9_KBN5Q2tfvJUmFk_J91j7M0m", "text_emb_bert.pt"),
    ("1PvP5NjmDf_Y_PkZl3l7r7cggWhxmK7aB", "text_emb_flant5.pt"),
]


def expected_size(url: str) -> int:
    out = subprocess.check_output(["curl", "-sIL", url], text=True, timeout=30)
    cl = -1
    for line in out.splitlines():
        if line.lower().startswith("content-length:"):
            cl = int(line.split(":", 1)[1].strip())
    return cl


def download_one(item: tuple[str, str]) -> tuple[str, bool, str]:
    cid, fn = item
    PRO_DIR.mkdir(parents=True, exist_ok=True)
    out = PRO_DIR / fn
    tmp = PRO_DIR / f"{fn}.tmp"
    url = f"https://drive.usercontent.google.com/download?id={cid}&export=download&confirm=t"

    err = ""
    for attempt in range(1, 6):
        try:
            exp = expected_size(url)
            if out.is_file() and exp > 0 and out.stat().st_size == exp:
                return (fn, True, f"already-valid ({exp/1e6:.1f} MB)")
            cmd = [
                "curl", "-fSL", "--retry", "5", "--retry-delay", "5",
                "-C", "-", "-o", str(tmp), url,
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            got = tmp.stat().st_size
            if exp > 0 and got != exp:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"size mismatch got={got} expected={exp}")
            tmp.rename(out)
            return (fn, True, f"{got/1e6:.1f} MB")
        except Exception as e:
            err = str(e)
            time.sleep(5 * attempt)
    return (fn, False, err)


def main() -> None:
    t0 = time.time()
    print(f"Downloading {len(FILES)} KLaR PrimeKG files into {PRO_DIR}...", flush=True)
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for fn, ok, info in ex.map(download_one, FILES):
            print(f"  [{'OK  ' if ok else 'FAIL'}] {fn}: {info} [{time.time()-t0:.0f}s]", flush=True)
            if not ok:
                failed.append((fn, info))
    if failed:
        print(f"FAILED: {failed}", file=sys.stderr)
        sys.exit(1)

    # Verify torch.load on all 4 files
    verify_code = (
        "import torch, pathlib\n"
        "d = pathlib.Path('/data2/cmdir/home/anhnv01/ltt/2026-ltt/klar/data/primekg/pro_data')\n"
        "for fn in ['train_triples.pt','text_emb_pubmedbert.pt','text_emb_bert.pt','text_emb_flant5.pt']:\n"
        "    x = torch.load(d / fn, map_location='cpu', weights_only=False)\n"
        "    print('[VERIFY]', fn, tuple(x.shape), x.dtype)\n"
    )
    subprocess.run([DGL_PYTHON, "-c", verify_code], check=True)
    DONE_DIR.mkdir(parents=True, exist_ok=True)
    (DONE_DIR / "KLAR_DATA_READY.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S %Z\n"))
    print(f"[OK] KLaR PrimeKG data verified & ready in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
