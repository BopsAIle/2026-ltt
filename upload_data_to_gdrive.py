#!/usr/bin/env python3
"""
Upload knowledge graph dataset files (splits, mappings, text verbalizations, folds)
to the Google Drive DATA folder: 1lV5nyFweInosJPRG9jqrMgwX5qWCr_34
"""

import json
import subprocess
import sys
import time
from pathlib import Path

DATA_ROOT_FOLDER_ID = "1lV5nyFweInosJPRG9jqrMgwX5qWCr_34"

DATASET_FOLDERS = {
    "kegg50k": "1z-qmLhopvb5bib3aVWNIsVkvkBlJEjdC",
    "hetionet_aligned": "1Hg0kR_ftkwkvt0eFA6bCDeBBkhZr9lWJ",
    "suppkg_v1": "1HKtqkhTH9QGz5o7ZtNQoV7Kf2nELnv2j",
    "hetionet": "1r1Y_wnMWE2D_7cCVwXFMt-WFNeAA8tiK",
    "suppkg": "13P8KQ-Qdnk-4TVHJT8l944tB7lH9yVus",
    "adint": "1f1VX7pAfsrs6latEpeJC1q-1woA8gnE4",
}

VALID_EXTS = {".tsv", ".txt", ".pkl", ".json", ".jsonl", ".md"}
LOG_FILE = Path("upload_data_progress.log")


def run_cmd(cmd):
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res


def get_already_uploaded():
    uploaded = set()
    if LOG_FILE.exists():
        with open(LOG_FILE) as f:
            for line in f:
                if line.startswith("SUCCESS:"):
                    parts = line.strip().split(" -> ")
                    if len(parts) >= 2:
                        uploaded.add(parts[0].replace("SUCCESS: ", "").strip())
    return uploaded


def main():
    root = Path("FuseLinker2026/fuselinker")
    uploaded = get_already_uploaded()
    total_files = []

    for ds, folder_id in DATASET_FOLDERS.items():
        ds_dir = root / ds
        if not ds_dir.exists():
            print(f"Warning: directory {ds_dir} does not exist, skipping.")
            continue
        files = sorted([f for f in ds_dir.iterdir() if f.is_file() and f.suffix in VALID_EXTS])
        for f in files:
            total_files.append((ds, folder_id, f))

    total_size_mb = sum(f.stat().st_size for _, _, f in total_files) / (1024 * 1024)
    print(f"Total files to process: {len(total_files)} ({total_size_mb:.2f} MB)", flush=True)
    print(f"Already uploaded: {len(uploaded)} files", flush=True)

    start_time = time.time()
    for i, (ds, folder_id, file_path) in enumerate(total_files, 1):
        rel_path = str(file_path)
        size_kb = file_path.stat().st_size / 1024
        size_mb = size_kb / 1024

        if rel_path in uploaded:
            print(f"[{i:02d}/{len(total_files)}] SKIP (Already uploaded): {ds}/{file_path.name}", flush=True)
            continue

        print(f"[{i:02d}/{len(total_files)}] Uploading {ds}/{file_path.name} ({size_mb:.2f} MB / {size_kb:.1f} KB)...", flush=True)
        t0 = time.time()
        success = False

        for attempt in range(1, 4):
            cmd = ["gdrive", "mutate", "upload", rel_path, "--parent", folder_id]
            res = run_cmd(cmd)
            if res.returncode == 0:
                elapsed = time.time() - t0
                speed = size_mb / elapsed if elapsed > 0 else 0
                out_msg = res.stdout.strip()
                print(f"  -> SUCCESS ({elapsed:.1f}s, {speed:.2f} MB/s): {out_msg}", flush=True)
                with open(LOG_FILE, "a") as f:
                    f.write(f"SUCCESS: {rel_path} -> {out_msg}\n")
                uploaded.add(rel_path)
                success = True
                break
            else:
                print(f"  -> ATTEMPT {attempt} FAILED: {res.stderr.strip()}", flush=True)
                time.sleep(2)

        if not success:
            print(f"FATAL: Failed to upload {rel_path} after 3 attempts.", flush=True)
            sys.exit(1)

    total_elapsed = time.time() - start_time
    print(f"\nALL {len(total_files)} UPLOADS COMPLETED SUCCESSFULLY in {total_elapsed/60:.2f} minutes!", flush=True)


if __name__ == "__main__":
    main()
