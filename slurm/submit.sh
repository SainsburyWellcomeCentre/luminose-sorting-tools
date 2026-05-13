#!/usr/bin/env bash
# ============================================================================
# Convenience wrapper around `sbatch slurm/run_kilosort_array.sbatch`.
#
# Counts the (animal, session) tasks the pipeline would run for the chosen
# config and submits exactly that many array tasks — so you don't have to
# compute N and stitch together --export/--array by hand.
#
# Usage:
#   slurm/submit.sh [SBATCH_OVERRIDES] [CONFIG_FILE] [-- PYTHON_ARGS]
#
# Examples:
#   slurm/submit.sh                                       # uses config.cluster.yml
#   slurm/submit.sh config.lums0014.yml                   # explicit config
#   slurm/submit.sh config.cluster.yml -- --overwrite     # forward to python
#
#   # Bump SLURM resources for this submission only (overrides the matching
#   # #SBATCH directives in run_kilosort_array.sbatch; nothing edited on disk):
#   slurm/submit.sh --time 48:00:00 config.cluster.yml
#   slurm/submit.sh --mem 128G --cpus-per-task 16 config.cluster.yml
#   slurm/submit.sh --gres gpu:a100:1 config.cluster.yml -- --max-parallel 4
#
# Recognised SBATCH overrides (forwarded verbatim to sbatch):
#   --time, -t                 wall-clock limit (e.g. 48:00:00)
#   --mem                      RAM per task (e.g. 128G)
#   --gres                     generic resource (e.g. gpu:a100:1)
#   --cpus-per-task, -c        CPU cores per task
#   --partition, -p            SLURM partition
#
# Both `--flag value` and `--flag=value` forms are accepted.  For any sbatch
# option not in this list, edit run_kilosort_array.sbatch in place or use
# raw `sbatch` directly.
#
# All paths are resolved against the repo root (the parent of this script),
# so you can run it from anywhere.
# ============================================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"
cd "${REPO_DIR}"

# Peel off any SBATCH override flags from the front of the argument list.
# They get forwarded to `sbatch` ahead of the script name, where they take
# precedence over the matching #SBATCH directives.
SBATCH_OVERRIDES=()
while (( $# > 0 )); do
    case "$1" in
        --)
            # `--` is the Python-args separator — leave it for the post-loop
            # logic to strip after consuming the optional config positional.
            break
            ;;
        --time=*|--mem=*|--gres=*|--cpus-per-task=*|--partition=*)
            SBATCH_OVERRIDES+=("$1"); shift
            ;;
        --time|-t|--mem|--gres|--cpus-per-task|-c|--partition|-p)
            if (( $# < 2 )); then
                echo "Missing value for $1" >&2
                exit 2
            fi
            SBATCH_OVERRIDES+=("$1" "$2"); shift 2
            ;;
        --*|-?)
            echo "Unknown flag for submit.sh: $1" >&2
            echo "Recognised: --time, --mem, --gres, --cpus-per-task, --partition" >&2
            echo "Python args go after '--', e.g. submit.sh config.yml -- --overwrite" >&2
            exit 2
            ;;
        *)
            break
            ;;
    esac
done

# Next positional (if any, and not the `--` separator) is the config path.
if (( $# > 0 )) && [[ "$1" != "--" ]]; then
    CONFIG_FILE="$1"; shift
else
    CONFIG_FILE="config.cluster.yml"
fi
# Strip optional `--` separator before forwarded Python args.
[[ "${1:-}" == "--" ]] && shift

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
if (( ${#SBATCH_OVERRIDES[@]} > 0 )); then
    echo "  sbatch overrides: ${SBATCH_OVERRIDES[*]}"
fi
exec sbatch \
    "${SBATCH_OVERRIDES[@]}" \
    --export=ALL,CONFIG_FILE="${CONFIG_FILE}",REPO_DIR="${REPO_DIR}" \
    --array=0-$((N - 1)) \
    "${REPO_DIR}/slurm/run_kilosort_array.sbatch" "$@"
