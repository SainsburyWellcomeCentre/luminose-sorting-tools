"""slurm/submit.sh argument handling, with sbatch and python stubbed on PATH."""
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def env(tmp_path):
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "activate").write_text("")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    calls = tmp_path / "sbatch_calls"
    (bin_ / "sbatch").write_text(f'#!/bin/bash\necho "$@" >> {calls}\necho 1234\n')
    (bin_ / "python").write_text(
        '#!/bin/bash\n'
        'for a in "$@"; do\n'
        '  [[ $a == --list-tasks ]] && { printf "A1/s1\\nA1/s2\\n"; exit 0; }\n'
        '  [[ $a == --estimate-disk ]] && { echo "  1.0 GiB total"; exit 0; }\n'
        'done\n')
    for f in ("sbatch", "python"):
        (bin_ / f).chmod(0o755)
    cfg = tmp_path / "cfg.yml"
    cfg.write_text("animals: [A1]\n")
    e = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", LST_ENV=str(tmp_path / "venv"))
    return {"env": e, "calls": calls, "cfg": cfg, "tmp": tmp_path}


def run(env, *args):
    return subprocess.run([str(REPO / "slurm" / "submit.sh"), *args], env=env["env"],
                          capture_output=True, text=True, cwd=env["tmp"])


def test_config_required(env):
    r = run(env)
    assert r.returncode == 2 and "required" in r.stderr


def test_unknown_flag(env):
    r = run(env, "--bogus", str(env["cfg"]))
    assert r.returncode == 2 and "Unknown option" in r.stderr


def test_array_submission(env):
    r = run(env, "--time", "48:00:00", "--mem=128G", "cfg.yml", "--", "--overwrite")
    assert r.returncode == 0, r.stderr
    call = env["calls"].read_text()
    assert "--time 48:00:00 --mem=128G" in call
    assert "--array=0-1" in call
    assert f"CONFIG_FILE={env['cfg']}" in call          # resolved against the caller's cwd
    assert "TASK_FILE=" in call and "_tasks.txt" in call
    assert call.rstrip().endswith("run_kilosort_array.sbatch --overwrite")
    task_file = call.split("TASK_FILE=")[1].split()[0]
    assert Path(task_file).read_text() == "A1/s1\nA1/s2\n"
    Path(task_file).unlink()
    assert "1.0 GiB total" in r.stdout and "array job 1234" in r.stdout


def test_check_mode(env):
    r = run(env, "--check", "--gres", "gpu:1", str(env["cfg"]))
    assert r.returncode == 0, r.stderr
    call = env["calls"].read_text()
    assert "check_environment.sbatch" in call and "--gres gpu:1" in call and "--array" not in call
    assert "check_1234.out" in r.stdout


def test_missing_env(env):
    env["env"]["LST_ENV"] = str(env["tmp"] / "nope")
    r = run(env, str(env["cfg"]))
    assert r.returncode == 1 and "No virtual environment" in r.stderr
