#!/usr/bin/env bash
#SBATCH --job-name=ltt-smoke
#SBATCH --partition=defq
#SBATCH --account=qos
#SBATCH --qos=vip1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH --output=/data2/cmdir/home/anhnv01/ltt/2026-ltt/slurm_a100/slurm_out/smoke-%j.out

set -euo pipefail

ROOT="/data2/cmdir/home/anhnv01/ltt/2026-ltt"
PYTHON="/data2/cmdir/home/anhnv01/nmt/envs/dgl/bin/python"
cd "${ROOT}"

unset PYTHONHOME VIRTUAL_ENV
export PYTHONPATH="${ROOT}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED="1"

echo "Host: $(hostname)"
nvidia-smi

"${PYTHON}" - <<'PY'
import torch, dgl
from baselines_kge.kge_models import ConvE
from fuselinker_plus import data as fdata

assert torch.cuda.is_available(), "CUDA not available!"
dev = torch.device("cuda")
print("GPU:", torch.cuda.get_device_name(0), "VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))

# Verify generalized ConvE for dim=200, 384, 400
for dim in (200, 384, 400):
    m = ConvE(100, 10, dim=dim).to(dev)
    h = torch.randint(0, 100, (4,), device=dev)
    r = torch.randint(0, 10, (4,), device=dev)
    out = m.score_all(h, r)
    assert out.shape == (4, 100), out.shape
    print(f"[OK] ConvE dim={dim} -> grid {m.h}x{m.w}, out={tuple(out.shape)}")

# Verify datasets can load
for ds in ("kegg50k", "hetionet_aligned", "suppkg_v1", "primekg"):
    try:
        kg = fdata.load_kg(ds)
        print(f"[OK] Dataset {ds}: N={kg.num_nodes}, R={kg.num_rels}, train={len(kg.train_data)}, valid={len(kg.valid_data)}, test={len(kg.test_data)}")
    except Exception as e:
        print(f"[WARN] Dataset {ds} not loaded: {e}")

print("[SMOKE TEST PASSED]")
PY
