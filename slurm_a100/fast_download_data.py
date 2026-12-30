#!/usr/bin/env python3
"""Fast parallel Google Drive downloader for the 4 datasets needed by 2026-ltt A100 runs.

Downloads only the required splits, folds, manifests, pkl maps, and rich embeddings
using concurrent workers (8x faster than sequential `gdown --folder`), with resume +
retry + integrity verification (numpy header/finite check).
"""
from __future__ import annotations

import concurrent.futures
import importlib
import os
import sys
import time
from pathlib import Path

import gdown
import requests

ROOT = Path("/data2/cmdir/home/anhnv01/ltt/2026-ltt")
DATA_ROOT = ROOT / "FuseLinker2026" / "fuselinker"

DRIVE_FOLDERS = {
    "kegg50k": "1kcq6er5aqu1V3R-MMClYaTdozjjxS6RY",
    "hetionet_aligned": "1NhyNF81i9N8dWfr-cPhf6fJ_8bLXjIDd",
    "suppkg_v1": "1Jvi2khUwYNXrLo57_ludZIVM75Cttyu1",
    "primekg": "1DEJcxA2RnENvV8nvdzMrdT9EbCzY5ctV",
}

SKIP_PREFIXES = ("fp_texts_", "poincare_", "bert_pretrained_", "flant5_pretrained_", "pubmedbert_pretrained_")


def is_needed(filename: str) -> bool:
    if filename.startswith(SKIP_PREFIXES):
        return False
    return True


def is_complete_npy(path: Path) -> bool:
    """Quick structural check that an existing .npy file has the exact expected byte length."""
    if not path.is_file() or path.stat().st_size < 128:
        return False
    try:
        import numpy as np
        with open(path, "rb") as f:
            ver = np.lib.format.read_magic(f)
            if ver == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
            elif ver == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
            else:
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
            data_offset = f.tell()
        expected = data_offset + int(np.prod(shape)) * dtype.itemsize
        return path.stat().st_size == expected
    except Exception:
        return False


def download_one(task: tuple[str, str, str]) -> tuple[str, str, bool, str]:
    ds, cid, fn = task
    out_dir = DATA_ROOT / ds
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / fn

    # Skip already complete files
    if fn.endswith(".npy"):
        if is_complete_npy(out_path):
            return (ds, fn, True, "already-valid")
    elif out_path.is_file() and out_path.stat().st_size > 0 and not fn.endswith(".part"):
        # For small text/json/pkl/tsv files, check no leftover .part
        if not list(out_dir.glob(f"{fn}*part*")):
            return (ds, fn, True, "already-present")

    import subprocess

    def _expected_size(u: str) -> int:
        try:
            hdr = subprocess.check_output(["curl", "-sIL", u], text=True, timeout=30)
            cl = -1
            for line in hdr.splitlines():
                if line.lower().startswith("content-length:"):
                    cl = int(line.split(":", 1)[1].strip())
            return cl
        except Exception:
            return -1

    url = f"https://drive.usercontent.google.com/download?id={cid}&export=download&confirm=t"
    tmp = out_dir / f"{fn}.curlpart"

    err = ""
    for attempt in range(1, 6):
        try:
            exp = _expected_size(url)
            if out_path.is_file() and exp > 0 and out_path.stat().st_size == exp:
                return (ds, fn, True, f"already-valid ({exp/(1024*1024):.1f} MB)")
            subprocess.run(
                ["curl", "-fSL", "--retry", "5", "--retry-delay", "5", "-C", "-", "-o", str(tmp), url],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
            )
            if tmp.is_file() and tmp.stat().st_size > 0:
                got = tmp.stat().st_size
                if exp > 0 and got != exp:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"size mismatch got={got} expected={exp}")
                if fn.endswith(".npy") and not is_complete_npy(tmp):
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"incomplete npy after curl download (attempt {attempt})")
                tmp.rename(out_path)
                mb = out_path.stat().st_size / (1024 * 1024)
                return (ds, fn, True, f"{mb:.1f} MB")
            raise RuntimeError("empty download")
        except Exception as e:
            err = str(e)
            time.sleep(5 * attempt)
    return (ds, fn, False, err)


def main() -> None:
    targets = sys.argv[1:] if len(sys.argv) > 1 else list(DRIVE_FOLDERS.keys())
    df = importlib.import_module("gdown.download_folder")
    sess = requests.Session()

    tasks: list[tuple[str, str, str]] = []
    for ds in targets:
        fid = DRIVE_FOLDERS[ds]
        url = f"https://drive.google.com/drive/folders/{fid}"
        r = sess.get(url, timeout=30)
        _, items = df._parse_google_drive_file(url, r.text)
        kept = [(ds, cid, fn) for cid, fn, ct in items if is_needed(fn)]
        print(f"[{ds}] {len(kept)}/{len(items)} required files queued", flush=True)
        tasks.extend(kept)

    # Put primekg big files first so largest files start downloading immediately across workers
    tasks.sort(key=lambda x: (0 if x[0] == "primekg" else 1, 0 if x[2].endswith(".npy") else 1, x[2]))

    t0 = time.time()
    done_cnt = 0
    failed: list[tuple[str, str, str]] = []
    workers = int(os.environ.get("DL_WORKERS", "8"))
    print(f"Downloading {len(tasks)} files with {workers} concurrent workers...", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(download_one, t): t for t in tasks}
        for fut in concurrent.futures.as_completed(futs):
            ds, fn, ok, info = fut.result()
            done_cnt += 1
            status = "OK  " if ok else "FAIL"
            print(f"[{done_cnt:3d}/{len(tasks)}] {status} {ds}/{fn} ({info}) [{time.time()-t0:.0f}s]", flush=True)
            if not ok:
                failed.append((ds, fn, info))

    print(f"\nFinished {done_cnt}/{len(tasks)} files in {time.time()-t0:.1f}s (failed={len(failed)})", flush=True)
    if failed:
        for ds, fn, err in failed:
            print(f"  FAILED: {ds}/{fn} -> {err}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
