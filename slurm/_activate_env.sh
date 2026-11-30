# Sourced by slurm/*.sh and slurm/*.sbatch: activate the project venv.
# Location: $LST_ENV, default /ceph/python_envs/$USER/luminose-sorting-tools.
# Override per command only, e.g.  LST_ENV=/other/path slurm/submit.sh ...
: "${LST_ENV:=/ceph/python_envs/${USER}/luminose-sorting-tools}"
if [[ ! -f "${LST_ENV}/bin/activate" ]]; then
    echo "No virtual environment at ${LST_ENV} (README: Install on the HPC; or pass LST_ENV=<path>)." >&2
    exit 1
fi
# shellcheck disable=SC1091
source "${LST_ENV}/bin/activate"
export LST_ENV
# Headless plotting and allocator settings (also set inside the Python scripts).
export QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
