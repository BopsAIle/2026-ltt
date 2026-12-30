#!/usr/bin/env bash
# Master SLURM submitter for 2026-ltt A100 experiments (updated for commit b042897).
#
# Usage:
#   bash slurm_a100/submit_all.sh --dry-run all
#   bash slurm_a100/submit_all.sh --after 107121 after_p0
#   bash slurm_a100/submit_all.sh {gate|smoke|p0|p0b|p04|p3a|p3b|p1|p14|p2|p34|p3_lite|p3_moe|after_p0|all}
set -euo pipefail

ROOT="/data2/cmdir/home/anhnv01/ltt/2026-ltt"
SLURM_DIR="${ROOT}/slurm_a100"
MANIFEST_DIR="${SLURM_DIR}/manifests"
WORKER="${SLURM_DIR}/run_array.sbatch"
mkdir -p "${SLURM_DIR}/slurm_out" "${SLURM_DIR}/logs" "${SLURM_DIR}/done"

DRY_RUN=0
AFTER_JID=""
AFTER_TYPE="afterany"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1; shift ;;
    --after)
      AFTER_JID="$2"; shift 2 ;;
    --afterok)
      AFTER_JID="$2"; AFTER_TYPE="afterok"; shift 2 ;;
    *)
      break ;;
  esac
done

TARGET="${1:-help}"
QOS="${QOS:-vip1}"
CONCURRENCY="${CONCURRENCY:-1}"

submit_wave() {
  local wave="$1"
  local manifest="${MANIFEST_DIR}/${2}"
  local time_limit="$3"
  local dep_jid="${4:-}"
  local dep_type="${5:-afterany}"

  if [[ ! -f "${manifest}" ]]; then
    echo "[ERROR] Missing manifest ${manifest}. Run: python3 slurm_a100/generate_manifests.py" >&2
    exit 1
  fi

  local count
  count=$(wc -l < "${manifest}")
  if [[ "${count}" -le 0 ]]; then
    echo "[SKIP] Empty manifest: ${manifest}"
    return 0
  fi
  local max_idx=$((count - 1))

  local cmd=(
    sbatch --parsable
    --job-name="${wave}"
    --qos="${QOS}"
    --time="${time_limit}"
    --array="0-${max_idx}%${CONCURRENCY}"
  )
  if [[ -n "${dep_jid}" ]]; then
    cmd+=(--dependency="${dep_type}:${dep_jid}")
  fi
  cmd+=("${WORKER}" "${wave}" "${manifest}")

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN] (${count} tasks) ${cmd[*]}" >&2
    echo "DRYRUN_${wave}"
  else
    local jid
    jid="$("${cmd[@]}")"
    echo "[SUBMITTED] ${wave} (${count} tasks, array 0-${max_idx}%${CONCURRENCY}, time=${time_limit}${dep_jid:+, ${dep_type}=${dep_jid}}) -> JobID ${jid}" >&2
    echo "${jid}"
  fi
}

submit_chain_after_p04() {
  local start_dep="$1"
  local start_type="${2:-afterany}"
  local j3a j3b j1 j14 j2 j34 j4
  j3a=$(submit_wave "ltt-w3a-smallkg" "wave3a_smallkg_bench.tsv"   "12:00:00" "${start_dep}" "${start_type}")
  j3b=$(submit_wave "ltt-w3b-auc"     "wave3b_auc_bench_stats.tsv" "24:00:00" "${j3a}")
  j1=$(submit_wave  "ltt-w1-p1"       "wave1_p1_baselines.tsv"     "24:00:00" "${j3b}")
  j14=$(submit_wave "ltt-w14-redgnn"  "wave14_p14_redgnn.tsv"      "36:00:00" "${j1}")
  j2=$(submit_wave  "ltt-w2-p2"       "wave2_p2_uniform.tsv"       "24:00:00" "${j14}")
  j34=$(submit_wave "ltt-w34-cs"      "wave34_p34_casestudies.tsv" "24:00:00" "${j2}")
  j4=$(submit_wave  "ltt-w4-lite-abl" "wave4_p3_lite_abl.tsv"      "24:00:00" "${j34}")
  submit_wave       "ltt-w5-moe-abl"  "wave5_p3_moe_abl.tsv"       "24:00:00" "${j4}" > /dev/null
}

submit_chain_after_p0() {
  local start_dep="$1"
  local start_type="${2:-afterany}"
  local j0b j04
  j0b=$(submit_wave "ltt-w0b-p0ext"   "wave0b_p0_extra.tsv"        "24:00:00" "${start_dep}" "${start_type}")
  j04=$(submit_wave "ltt-w04-p04"     "wave04_p04_klar_b0.tsv"     "24:00:00" "${j0b}")
  submit_chain_after_p04 "${j04}" "afterany"
}

case "${TARGET}" in
  gate)
    cmd=(sbatch --parsable --qos="${QOS}" "${SLURM_DIR}/data_gate.sbatch")
    if [[ "${DRY_RUN}" -eq 1 ]]; then echo "[DRY-RUN] ${cmd[*]}"; else
      jid="$("${cmd[@]}")"; echo "[SUBMITTED] ltt-data-gate -> JobID ${jid}" >&2; echo "${jid}"
    fi ;;
  smoke)
    cmd=(sbatch --parsable --qos="${QOS}")
    [[ -n "${AFTER_JID}" ]] && cmd+=(--dependency="${AFTER_TYPE}:${AFTER_JID}")
    cmd+=("${SLURM_DIR}/smoke_test.sbatch")
    if [[ "${DRY_RUN}" -eq 1 ]]; then echo "[DRY-RUN] ${cmd[*]}"; else
      jid="$("${cmd[@]}")"; echo "[SUBMITTED] ltt-smoke -> JobID ${jid}" >&2; echo "${jid}"
    fi ;;
  p0)
    submit_wave "ltt-w0-p0"       "wave0_p0_primekg.tsv"       "12:00:00" "${AFTER_JID}" "${AFTER_TYPE}" > /dev/null ;;
  p0b)
    submit_wave "ltt-w0b-p0ext"   "wave0b_p0_extra.tsv"        "12:00:00" "${AFTER_JID}" "${AFTER_TYPE}" > /dev/null ;;
  p04)
    submit_wave "ltt-w04-p04"     "wave04_p04_klar_b0.tsv"     "12:00:00" "${AFTER_JID}" "${AFTER_TYPE}" > /dev/null ;;
  p3a)
    submit_wave "ltt-w3a-smallkg" "wave3a_smallkg_bench.tsv"   "06:00:00" "${AFTER_JID}" "${AFTER_TYPE}" > /dev/null ;;
  p3b)
    submit_wave "ltt-w3b-auc"     "wave3b_auc_bench_stats.tsv" "08:00:00" "${AFTER_JID}" "${AFTER_TYPE}" > /dev/null ;;
  p1)
    submit_wave "ltt-w1-p1"       "wave1_p1_baselines.tsv"     "12:00:00" "${AFTER_JID}" "${AFTER_TYPE}" > /dev/null ;;
  p14)
    submit_wave "ltt-w14-redgnn"  "wave14_p14_redgnn.tsv"      "12:00:00" "${AFTER_JID}" "${AFTER_TYPE}" > /dev/null ;;
  p2)
    submit_wave "ltt-w2-p2"       "wave2_p2_uniform.tsv"       "12:00:00" "${AFTER_JID}" "${AFTER_TYPE}" > /dev/null ;;
  p34)
    submit_wave "ltt-w34-cs"      "wave34_p34_casestudies.tsv" "08:00:00" "${AFTER_JID}" "${AFTER_TYPE}" > /dev/null ;;
  p3_lite)
    submit_wave "ltt-w4-lite-abl" "wave4_p3_lite_abl.tsv"      "12:00:00" "${AFTER_JID}" "${AFTER_TYPE}" > /dev/null ;;
  p3_moe)
    submit_wave "ltt-w5-moe-abl"  "wave5_p3_moe_abl.tsv"       "12:00:00" "${AFTER_JID}" "${AFTER_TYPE}" > /dev/null ;;
  after_p04)
    submit_chain_after_p04 "${AFTER_JID}" "${AFTER_TYPE}" ;;
  after_p0)
    submit_chain_after_p0 "${AFTER_JID}" "${AFTER_TYPE}" ;;
  all)
    jid0=$(submit_wave "ltt-w0-p0" "wave0_p0_primekg.tsv" "12:00:00" "${AFTER_JID}" "${AFTER_TYPE}")
    submit_chain_after_p0 "${jid0}" "afterany" ;;
  *)
    echo "Usage: bash slurm_a100/submit_all.sh [--dry-run] [--after JID | --afterok JID] {gate|smoke|p0|p0b|p04|p3a|p3b|p1|p14|p2|p34|p3_lite|p3_moe|after_p0|all}"
    exit 1 ;;
esac
