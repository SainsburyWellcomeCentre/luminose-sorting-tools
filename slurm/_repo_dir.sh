# Sourced by the sbatch scripts: cd to the repo root.
# SLURM runs a copy of the script from its spool dir, so prefer REPO_DIR
# (set by submit.sh), then the submit directory.
: "${REPO_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"
if [[ ! -f "${REPO_DIR}/01_run_kilosort4.py" ]]; then
    echo "REPO_DIR is not the repo root: ${REPO_DIR}. Submit with slurm/submit.sh." >&2
    exit 1
fi
cd "${REPO_DIR}"
