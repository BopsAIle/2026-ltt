#!/usr/bin/env python3
import subprocess
import sys
import time
from pathlib import Path

DATASETS = {
    "kegg50k": "1KIcmhJFLZXpgAmdcHMVU_gXXRqsYavh1",
    "hetionet_aligned": "1ibz568J7KnOPFVPTQ0XAAmpgb9YAlZej",
    "suppkg_v1": "1vw7wP1-JOUiMFweGMabEnq64ak8INbVA",
    "hetionet": "1Ub53QWLJJXPY004V3Ya6ebw3_5donaYu",
    "suppkg": "1kfbRGkYijBdZ9HW_LudfANy3Z4CHm-p-",
}

LOG_FILE = Path("upload_progress.log")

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
    for ds, folder_id in DATASETS.items():
        ds_dir = root / ds
        if not ds_dir.exists():
            continue
        for f in sorted(ds_dir.glob("*.npy")):
            total_files.append((ds, folder_id, f))
            
    total_size_mb = sum(f.stat().st_size for _, _, f in total_files) / (1024 * 1024)
    print(f"Total .npy files: {len(total_files)} ({total_size_mb:.1f} MB)", flush=True)
    
    start_time = time.time()
    for i, (ds, folder_id, file_path) in enumerate(total_files, 1):
        rel_path = str(file_path)
        size_mb = file_path.stat().st_size / (1024 * 1024)
        if rel_path in uploaded:
            print(f"[{i}/{len(total_files)}] SKIP (Already uploaded): {file_path.name} ({ds})", flush=True)
            continue
            
        print(f"[{i}/{len(total_files)}] Uploading {file_path.name} ({size_mb:.1f} MB) -> {ds}...", flush=True)
        t0 = time.time()
        
        success = False
        for attempt in range(1, 4):
            cmd = ["gdrive", "mutate", "upload", rel_path, "--parent", folder_id]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0:
                elapsed = time.time() - t0
                speed = size_mb / elapsed if elapsed > 0 else 0
                print(f"  -> SUCCESS ({elapsed:.1f}s, {speed:.1f} MB/s): {res.stdout.strip()}", flush=True)
                with open(LOG_FILE, "a") as f:
                    f.write(f"SUCCESS: {rel_path} -> {res.stdout.strip()}\n")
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
    print(f"\nALL {len(total_files)} UPLOADS COMPLETED SUCCESSFULLY in {total_elapsed/60:.1f} minutes!", flush=True)

if __name__ == "__main__":
    main()
