"""Fault-tolerant resumable parallel-range downloader for BioWordVec_PubMed_MIMICIII_d200.vec.bin."""
from __future__ import annotations

import concurrent.futures
import time
import urllib.request
from pathlib import Path

URL = "https://ftp.ncbi.nlm.nih.gov/pub/lu/Suppl/BioSentVec/BioWordVec_PubMed_MIMICIII_d200.vec.bin"
OUT = Path("/home/anhlq/Documents/2026-ltt/baselines_llm/cache/BioWordVec_PubMed_MIMICIII_d200.vec.bin")
NUM_WORKERS = 8
BLOCK_MB = 32


def get_size() -> int:
    req = urllib.request.Request(URL, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return int(resp.headers["Content-Length"])


def download_chunk(args) -> tuple[int, int, str]:
    idx, start, end, part_dir = args
    part_path = part_dir / f"part_{idx:05d}"
    expected = end - start + 1
    if part_path.exists() and part_path.stat().st_size == expected:
        return idx, expected, "cached"

    for attempt in range(5):
        try:
            have = part_path.stat().st_size if part_path.exists() else 0
            if have > expected:
                part_path.unlink()
                have = 0
            if have == expected:
                return idx, expected, "ok"
            req = urllib.request.Request(
                URL,
                headers={
                    "User-Agent": "Mozilla/5.0",
                    "Range": f"bytes={start + have}-{end}",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                mode = "ab" if have > 0 else "wb"
                with open(part_path, mode) as f:
                    while True:
                        buf = resp.read(512 * 1024)
                        if not buf:
                            break
                        f.write(buf)
            if part_path.stat().st_size == expected:
                return idx, expected, "ok"
        except Exception as e:
            last_err = str(e)
            time.sleep(2 * (attempt + 1))
    return idx, 0, f"FAIL:{last_err}"


def main():
    total = get_size()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    part_dir = OUT.parent / "biowordvec_parts"
    part_dir.mkdir(parents=True, exist_ok=True)

    block = BLOCK_MB * 1024 * 1024
    all_tasks = []
    pos = 0
    idx = 0
    while pos < total:
        end = min(pos + block - 1, total - 1)
        all_tasks.append((idx, pos, end, part_dir))
        pos = end + 1
        idx += 1

    t0 = time.time()
    for round_i in range(1, 6):
        pending = [
            t for t in all_tasks
            if not ((part_dir / f"part_{t[0]:05d}").exists()
                    and (part_dir / f"part_{t[0]:05d}").stat().st_size == (t[2] - t[1] + 1))
        ]
        done_already = len(all_tasks) - len(pending)
        print(
            f"[Round {round_i}] {done_already}/{len(all_tasks)} chunks already complete, "
            f"{len(pending)} remaining ({NUM_WORKERS} workers)...",
            flush=True,
        )
        if not pending:
            break

        completed_now = 0
        failed_now = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_WORKERS) as ex:
            futs = [ex.submit(download_chunk, t) for t in pending]
            for fut in concurrent.futures.as_completed(futs):
                cidx, sz, status = fut.result()
                if sz > 0:
                    completed_now += 1
                else:
                    failed_now += 1
                total_done = done_already + completed_now
                if (completed_now + failed_now) % 16 == 0 or (completed_now + failed_now) == len(pending):
                    el = time.time() - t0
                    mbps = (completed_now * BLOCK_MB) / max(el, 1e-6)
                    rem_chunks = len(all_tasks) - total_done
                    eta_m = (rem_chunks * BLOCK_MB) / max(mbps, 0.1) / 60.0
                    print(
                        f"  {total_done:3d}/{len(all_tasks)} done | fail={failed_now} | "
                        f"{mbps:.2f} MB/s | ETA {eta_m:.1f}m",
                        flush=True,
                    )

    # Final verification
    for i, s, e, _ in all_tasks:
        pp = part_dir / f"part_{i:05d}"
        if not pp.exists() or pp.stat().st_size != (e - s + 1):
            raise RuntimeError(f"Chunk {i} still incomplete after 5 rounds!")

    print("Assembling final .vec.bin...", flush=True)
    with open(OUT, "wb") as out_f:
        for i, _, _, _ in all_tasks:
            pp = part_dir / f"part_{i:05d}"
            with open(pp, "rb") as pf:
                while True:
                    b = pf.read(8 * 1024 * 1024)
                    if not b:
                        break
                    out_f.write(b)
            pp.unlink()
    part_dir.rmdir()
    print(f"Download complete: {OUT} ({OUT.stat().st_size/1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
