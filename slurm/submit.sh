#!/usr/bin/env bash
# Submit the sorting array (or, with --check, the environment-check job).
#
#   slurm/submit.sh [--check] [--max-concurrent K] [SBATCH_OVERRIDES] CONFIG [-- PYTHON_ARGS]
#
#   --check                    submit slurm/check_environment.sbatch instead
#                              (DRY_RUN_FIRST=1 adds a dry run of the first task)
#   --max-concurrent K         run at most K array tasks at once (--array=...%K)
#   --time, -t  --mem  --gres  --cpus-per-task, -c  --partition, -p
#                              forwarded to sbatch (`--flag value` or `--flag=value`)
#   CONFIG                     run config (required)
#   PYTHON_ARGS                forwarded to 01_run_kilosort4.py in every task
#                              (e.g. --overwrite, --max-parallel 2)
#
# One array task per probe stream (<animal>/<session>/<stream>). Writes
# slurm/logs/<timestamp>_tasks.txt (the array's task manifest) and sends job
# output to slurm/logs/. Env location: LST_ENV (see _activate_env.sh).
set -euo pipefail

usage() { sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; }

CHECK=0
MAX_CONCURRENT=""
SBATCH_OVERRIDES=()
while (( $# > 0 )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --check) CHECK=1; shift ;;
        --max-concurrent=*) MAX_CONCURRENT="${1#*=}"; shift ;;
        --max-concurrent)
            if (( $# < 2 )); then echo "Missing value for $1" >&2; exit 2; fi
            MAX_CONCURRENT="$2"; shift 2 ;;
        --) break ;;
        --time=*|--mem=*|--gres=*|--cpus-per-task=*|--partition=*)
            SBATCH_OVERRIDES+=("$1"); shift ;;
        --time|-t|--mem|--gres|--cpus-per-task|-c|--partition|-p)
            if (( $# < 2 )); then echo "Missing value for $1" >&2; exit 2; fi
            SBATCH_OVERRIDES+=("$1" "$2"); shift 2 ;;
        -*)
            echo "Unknown option: $1 (python options go after '--')" >&2; usage >&2; exit 2 ;;
        *) break ;;
    esac
done

if [[ -n "${MAX_CONCURRENT}" && ! "${MAX_CONCURRENT}" =~ ^[1-9][0-9]*$ ]]; then
    echo "--max-concurrent needs a positive integer, got '${MAX_CONCURRENT}'" >&2; exit 2
fi

if (( $# == 0 )) || [[ "$1" == "--" ]]; then
    echo "A run config is required." >&2; usage >&2; exit 2
fi
CONFIG_FILE="$1"; shift
[[ "${1:-}" == "--" ]] && shift
PY_ARGS=("$@")

if [[ ! -f "${CONFIG_FILE}" ]]; then
    echo "Config file not found: ${CONFIG_FILE}" >&2; exit 1
fi
CONFIG_FILE="$(cd "$(dirname "${CONFIG_FILE}")" && pwd)/$(basename "${CONFIG_FILE}")"

REPO_DIR="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"
cd "${REPO_DIR}"
# shellcheck disable=SC1091
source slurm/_activate_env.sh

LOG_DIR="${REPO_DIR}/slurm/logs"
mkdir -p "${LOG_DIR}"
TS="$(date +%Y%m%d_%H%M%S)"
EXPORT="ALL,CONFIG_FILE=${CONFIG_FILE},REPO_DIR=${REPO_DIR},LST_ENV=${LST_ENV}"

if (( CHECK )); then
    JOB_ID="$(sbatch --parsable "${SBATCH_OVERRIDES[@]+"${SBATCH_OVERRIDES[@]}"}" \
        --export="${EXPORT},DRY_RUN_FIRST=${DRY_RUN_FIRST:-0}" \
        --output="${LOG_DIR}/check_%j.out" --error="${LOG_DIR}/check_%j.out" \
        slurm/check_environment.sbatch)"
    JOB_ID="${JOB_ID%%;*}"
    echo "Submitted environment check: job ${JOB_ID}"
    echo "Output: ${LOG_DIR}/check_${JOB_ID}.out"
    exit 0
fi

TASK_FILE="${LOG_DIR}/${TS}_tasks.txt"
python 01_run_kilosort4.py -f "${CONFIG_FILE}" --list-tasks > "${TASK_FILE}"
N=$(grep -c . "${TASK_FILE}" || true)
if (( N == 0 )); then
    echo "No (animal, session, stream) tasks from ${CONFIG_FILE}; check raw_data_path, animals, sessions." >&2
    rm -f "${TASK_FILE}"; exit 1
fi

OVERWRITE=()
for a in "${PY_ARGS[@]+"${PY_ARGS[@]}"}"; do [[ "$a" == "--overwrite" ]] && OVERWRITE=(--overwrite); done
echo "Disk estimate (pending shanks, bad channels not subtracted):"
python 01_run_kilosort4.py -f "${CONFIG_FILE}" --estimate-disk "${OVERWRITE[@]+"${OVERWRITE[@]}"}"

ARRAY="0-$((N - 1))"
[[ -n "${MAX_CONCURRENT}" ]] && ARRAY+="%${MAX_CONCURRENT}"
JOB_ID="$(sbatch --parsable "${SBATCH_OVERRIDES[@]+"${SBATCH_OVERRIDES[@]}"}" \
    --export="${EXPORT},TASK_FILE=${TASK_FILE}" \
    --array="${ARRAY}" \
    --output="${LOG_DIR}/ks4_%A_%a.out" --error="${LOG_DIR}/ks4_%A_%a.err" \
    slurm/run_kilosort_array.sbatch "${PY_ARGS[@]+"${PY_ARGS[@]}"}")"
JOB_ID="${JOB_ID%%;*}"
echo "Submitted ${N} task(s) as array job ${JOB_ID} (config ${CONFIG_FILE})"
(( ${#SBATCH_OVERRIDES[@]} )) && echo "  sbatch overrides: ${SBATCH_OVERRIDES[*]}"
[[ -n "${MAX_CONCURRENT}" ]] && echo "  at most ${MAX_CONCURRENT} task(s) at once"
echo "  tasks: ${TASK_FILE}"
echo "  logs:  ${LOG_DIR}/ks4_${JOB_ID}_<index>.{out,err}"
