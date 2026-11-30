import json
import os
import socket


def test_gpu_activity_marks_overlap(run_mod):
    act = run_mod.GpuActivity()
    a = act.start(0)
    assert a["shared"] is False
    b = act.start(0)          # sibling on the same GPU
    c = act.start(1)          # other GPU
    assert a["shared"] and b["shared"] and not c["shared"]
    act.stop(a); act.stop(b)
    d = act.start(0)
    assert d["shared"] is False


def test_lock_is_exclusive_and_stale_detection(run_mod, tmp_path):
    lock = tmp_path / ".sort.lock"
    ok, _ = run_mod.acquire_session_lock(lock)
    assert ok
    ok2, why = run_mod.acquire_session_lock(lock)   # our own PID is alive
    assert not ok2 and "rm '" in why
    # same host, dead PID → stale, taken over
    lock.write_text(json.dumps({"host": socket.gethostname(), "pid": 2 ** 22 + 12345}))
    ok3, _ = run_mod.acquire_session_lock(lock)
    assert ok3 and json.loads(lock.read_text())["pid"] == os.getpid()
    # other host → never auto-removed
    lock.write_text(json.dumps({"host": "other-node", "pid": 1, "slurm_job_id": "42"}))
    ok4, why = run_mod.acquire_session_lock(lock)
    assert not ok4 and "other-node" in why and "42" in why


def test_dat_path_made_relative(run_mod, tmp_path):
    (tmp_path / "params.py").write_text(
        "n_channels_dat = 90\noffset = 0\nsample_rate = 30000.0\ndtype = 'int16'\n"
        "hp_filtered = False\ndat_path = ['/abs/somewhere/recording.dat']\n")
    (tmp_path / "recording.dat").write_bytes(b"\0" * 4)
    assert run_mod.make_dat_path_relative(tmp_path)
    text = (tmp_path / "params.py").read_text()
    assert "dat_path = 'recording.dat'" in text and "/abs/" not in text and "n_channels_dat = 90" in text


def test_dat_path_untouched_without_recording(run_mod, tmp_path):
    (tmp_path / "params.py").write_text("dat_path = ['/abs/recording.dat']\n")
    assert not run_mod.make_dat_path_relative(tmp_path)


def test_run_tag_unique_per_array_task(run_mod, monkeypatch):
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "77")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
    assert run_mod.run_tag().endswith("_job77_3")
