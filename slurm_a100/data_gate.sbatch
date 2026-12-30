#!/usr/bin/env bash
#SBATCH --job-name=ltt-data-gate
#SBATCH --partition=defq
#SBATCH --account=qos
#SBATCH --qos=vip1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=06:00:00
#SBATCH --output=/data2/cmdir/home/anhnv01/ltt/2026-ltt/slurm_a100/slurm_out/data-gate-%j.out

# Lightweight 0-GPU SLURM gate job: waits on NFS until bright92 finishes downloading
# and verifying all 4 datasets (slurm_a100/done/DATA_READY.done), then exits 0 so
# dependent GPU waves can start automatically.
set -euo pipefail

ROOT="/data2/cmdir/home/anhnv01/ltt/2026-ltt"
READY="${ROOT}/slurm_a100/done/DATA_READY.done"
FAILED="${ROOT}/slurm_a100/done/DATA_FAILED.flag"

echo "Data gate started on $(hostname) at $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "Waiting for: ${READY}"

while true; do
  if [[ -f "${READY}" ]]; then
    echo "[OK] Data ready marker detected at $(date '+%Y-%m-%d %H:%M:%S %Z'):"
    cat "${READY}"
    exit 0
  fi
  if [[ -f "${FAILED}" ]]; then
    echo "[FATAL] Data download failed marker detected:" >&2
    cat "${FAILED}" >&2
    exit 1
  fi
  sleep 30
done
