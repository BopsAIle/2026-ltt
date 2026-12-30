#!/usr/bin/env bash
#SBATCH --partition=defq
#SBATCH --account=qos
#SBATCH --qos=vip1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=/data2/cmdir/home/anhnv01/ltt/2026-ltt/slurm_a100/slurm_out/%x-%A_%a.out

set -euo pipefail

WAVE_NAME="${1:?Usage: run_array.sbatch <wave_name> <manifest_tsv>}"
MANIFEST="${2:?Usage: run_array.sbatch <wave_name> <manifest_tsv>}"

ROOT="/data2/cmdir/home/anhnv01/ltt/2026-ltt"
PYTHON="/data2/cmdir/home/anhnv01/nmt/envs/dgl/bin/python"
DONE_DIR="${ROOT}/slurm_a100/done/${WAVE_NAME}"
LOG_DIR="${ROOT}/slurm_a100/logs/${WAVE_NAME}"
mkdir -p "${DONE_DIR}" "${LOG_DIR}"

cd "${ROOT}"

# Clean environment isolation
unset PYTHONHOME
unset VIRTUAL_ENV
export PYTHONPATH="${ROOT}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED="1"
export DGLBACKEND="pytorch"

# Fail fast if FuseLinker2026 code/data setup has not been run
if [[ ! -f "${ROOT}/FuseLinker2026/fuselinker/common/myutils.py" ]]; then
  echo "[FATAL] Missing ${ROOT}/FuseLinker2026/fuselinker/common/myutils.py" >&2
  echo "        Run: bash ${ROOT}/slurm_a100/00_setup_env_and_data.sh" >&2
  exit 2
fi

LINE_NUM=$((SLURM_ARRAY_TASK_ID + 1))
ROW="$(sed -n "${LINE_NUM}p" "${MANIFEST}")"
if [[ -z "${ROW}" ]]; then
  echo "[FATAL] No task at line ${LINE_NUM} (SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}) in ${MANIFEST}" >&2
  exit 3
fi

TASK_ID="${ROW%%$'\t'*}"
RAW_CMD="${ROW#*$'\t'}"
CMD="${RAW_CMD//\{PYTHON\}/${PYTHON}}"

DONE_FILE="${DONE_DIR}/${TASK_ID}.done"
LOG_FILE="${LOG_DIR}/${TASK_ID}.log"

echo "============================================================"
echo "Wave      : ${WAVE_NAME}"
echo "Task      : ${TASK_ID} (array index ${SLURM_ARRAY_TASK_ID})"
echo "Job ID    : ${SLURM_JOB_ID} (Array ${SLURM_ARRAY_JOB_ID:-n/a})"
echo "Host      : $(hostname)"
echo "GPU       : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo unknown)"
echo "Start     : $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "Command   : ${CMD}"
echo "============================================================"

if [[ -f "${DONE_FILE}" ]]; then
  echo "[SKIP] Already completed: ${DONE_FILE}"
  exit 0
fi

set +e
bash -c "${CMD}" > "${LOG_FILE}" 2>&1
RC=$?
set -e

echo "Exit code : ${RC}"
echo "End       : $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "--- Tail of ${LOG_FILE} ---"
tail -n 25 "${LOG_FILE}" || true

if [[ ${RC} -eq 0 ]]; then
  date '+%Y-%m-%d %H:%M:%S %Z' > "${DONE_FILE}"
  echo "[DONE] ${TASK_ID}"
else
  echo "[FAIL] ${TASK_ID} (exit ${RC}) — see ${LOG_FILE}" >&2
  exit ${RC}
fi
