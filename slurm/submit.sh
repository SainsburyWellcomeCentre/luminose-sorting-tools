#!/usr/bin/env bash
# ============================================================================
# Convenience wrapper around `sbatch slurm/run_kilosort_array.sbatch`.
#
# Counts the (animal, session) tasks the pipeline would run for the chosen
# config and submits exactly that many array tasks — so you don't have to
# compute N and stitch together --export/--array by hand.
#
# Usage:
#   slurm/submit.sh                                  # uses config.cluster.yml
#   slurm/submit.sh config.lums0014.yml              # explicit config
#   slurm/submit.sh config.cluster.yml -- --overwrite
#       # everything after `--` is forwarded to 01_run_kilosort4.py
#
# All paths are resolved against the repo root (the parent of this script),
# so you can run it from anywhere.
# ============================================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"
cd "${REPO_DIR}"

CONFIG_FILE="${1:-config.cluster.yml}"
if (( $# > 0 )); then shift; fi
# Strip optional `--` separator before forwarded args.
if [[ "${1:-}" == "--" ]]; then shift; fi

# Resolve CONFIG_FILE to an absolute path so sbatch can find it after staging.
if [[ "${CONFIG_FILE}" != /* ]]; then
    CONFIG_FILE="${REPO_DIR}/${CONFIG_FILE}"
fi
if [[ ! -f "${CONFIG_FILE}" ]]; then
    echo "Config file not found: ${CONFIG_FILE}" >&2
    echo "Pass a config path as the first argument, or create ${REPO_DIR}/config.cluster.yml." >&2
    exit 1
fi

N=$(python 01_run_kilosort4.py -f "${CONFIG_FILE}" --list-tasks | wc -l)
if (( N == 0 )); then
    echo "No (animal, session) tasks discovered from ${CONFIG_FILE}." >&2
    echo "Check raw_data_path / animals / sessions filter in the config." >&2
    exit 1
fi

echo "Submitting ${N} task(s) from ${CONFIG_FILE}"
exec sbatch \
    --export=ALL,CONFIG_FILE="${CONFIG_FILE}",REPO_DIR="${REPO_DIR}" \
    --array=0-$((N - 1)) \
    "${REPO_DIR}/slurm/run_kilosort_array.sbatch" "$@"
