#!/usr/bin/env bash
# Setup FuseLinker2026 code + Google Drive datasets/embeddings for A100 SLURM runs.
# Usage:
#   bash slurm_a100/00_setup_env_and_data.sh                  # all 4 datasets + FuseLinker2026 code
#   bash slurm_a100/00_setup_env_and_data.sh primekg          # only primekg (to start P0 ASAP)
#   bash slurm_a100/00_setup_env_and_data.sh primekg kegg50k  # selected datasets
set -euo pipefail

ROOT="/data2/cmdir/home/anhnv01/ltt/2026-ltt"
PYTHON="/data2/cmdir/home/anhnv01/nmt/envs/dgl/bin/python"
GDOWN="/data2/cmdir/home/anhnv01/.local/bin/gdown"
FL_DIR="${ROOT}/FuseLinker2026"
DATA_ROOT="${FL_DIR}/fuselinker"

# Public Google Drive folder IDs under "ĐỒ ÁN" (1d0OS95uGplf34aMMl4jqAek37Ps0swJs)
declare -A DRIVE_IDS=(
  [primekg]="1DEJcxA2RnENvV8nvdzMrdT9EbCzY5ctV"
  [kegg50k]="1kcq6er5aqu1V3R-MMClYaTdozjjxS6RY"
  [hetionet_aligned]="1NhyNF81i9N8dWfr-cPhf6fJ_8bLXjIDd"
  [suppkg_v1]="1Jvi2khUwYNXrLo57_ludZIVM75Cttyu1"
)

if [[ $# -gt 0 ]]; then
  TARGETS=("$@")
else
  TARGETS=(primekg kegg50k hetionet_aligned suppkg_v1)
fi

echo "=== [1/3] Checking FuseLinker2026 repository ==="
if [[ ! -f "${DATA_ROOT}/common/myutils.py" ]]; then
  rm -rf "${FL_DIR}"
  echo "Cloning (shallow) https://github.com/BopsAIle/FuseLinker2026.git -> ${FL_DIR}"
  git clone --depth 1 https://github.com/BopsAIle/FuseLinker2026.git "${FL_DIR}"
else
  echo "[OK] FuseLinker2026 code already present at ${FL_DIR}"
fi

echo "=== [2/3] Downloading datasets & embeddings from Google Drive (parallel) ==="
if [[ ! -x "${GDOWN}" ]]; then
  echo "[ERROR] gdown not found at ${GDOWN}" >&2
  exit 1
fi

DL_LOG_DIR="${ROOT}/slurm_a100/logs/setup_dl"
mkdir -p "${DL_LOG_DIR}"
PIDS=()
DS_LIST=()

for ds in "${TARGETS[@]}"; do
  fid="${DRIVE_IDS[$ds]:-}"
  if [[ -z "${fid}" ]]; then
    echo "[ERROR] Unknown dataset '${ds}'. Valid: ${!DRIVE_IDS[*]}" >&2
    exit 1
  fi
  out_dir="${DATA_ROOT}/${ds}"
  mkdir -p "${out_dir}"
  echo "--- Starting download: ${ds} (Drive folder ${fid}) -> ${out_dir} ---"
  "${GDOWN}" --folder "https://drive.google.com/drive/folders/${fid}" \
    -O "${out_dir}" --remaining-ok --continue > "${DL_LOG_DIR}/${ds}.log" 2>&1 &
  PIDS+=($!)
  DS_LIST+=("${ds}")
done

FAILED=0
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}"; then
    echo "[OK] Download finished: ${DS_LIST[$i]}"
  else
    echo "[FAIL] Download failed: ${DS_LIST[$i]} (see ${DL_LOG_DIR}/${DS_LIST[$i]}.log)" >&2
    tail -n 15 "${DL_LOG_DIR}/${DS_LIST[$i]}.log" >&2 || true
    FAILED=1
  fi
done
if [[ ${FAILED} -ne 0 ]]; then
  exit 1
fi

echo "=== [3/3] Verifying required files & Python imports ==="
export PYTHONPATH="${ROOT}"
"${PYTHON}" - "${TARGETS[@]}" <<'PY'
import os, sys
from pathlib import Path

root = Path("/data2/cmdir/home/anhnv01/ltt/2026-ltt")
data_root = root / "FuseLinker2026" / "fuselinker"

# Verify critical imports
import torch, dgl, numpy, pandas, scipy, sklearn
print(f"[OK] Python {sys.version.split()[0]} | torch={torch.__version__} (cuda={torch.version.cuda}) | dgl={dgl.__version__}")

import fuselinker_plus.data
import fuselinker_v2.train
import fuselinker_moe.train
import prismlink_lite.train
import baselines_kge.run_kge
print("[OK] All 2026-ltt training modules imported cleanly.")

missing = []
for ds in sys.argv[1:]:
    d = data_root / ds
    has_tsv = all((d / f"{s}.tsv").is_file() for s in ("train", "valid", "test"))
    has_txt = all((d / f"{s}.txt").is_file() for s in ("train", "valid", "test"))
    if not (has_tsv or has_txt):
        missing.append(f"{ds}: missing train/valid/test splits")
    if not (d / "fp_folds.tsv").is_file():
        missing.append(f"{ds}: missing fp_folds.tsv")
    for enc in ("pubmedbert", "bert", "flant5"):
        for fn in (
            f"fp_name_rich_{enc}_768.npy",
            f"fp_graphtext_rich_{enc}_768_full.npy",
            f"fp_graphtext_rich_{enc}_768_fold0.npy",
            f"fp_graphtext_rich_{enc}_768_fold1.npy",
            f"fp_graphtext_rich_{enc}_768_fold2.npy",
        ):
            if not (d / fn).is_file():
                missing.append(f"{ds}/{fn}")

if missing:
    print("[WARN] Missing files:")
    for m in missing:
        print("  -", m)
    sys.exit(1)
print(f"[OK] All required splits & embeddings verified for: {', '.join(sys.argv[1:])}")
PY
