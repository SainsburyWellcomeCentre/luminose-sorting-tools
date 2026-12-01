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


# ── GPU budget pool ────────────────────────────────────────────────────────────

import logging
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

import pipeline_config as pc

REPO = Path(__file__).resolve().parents[1]


def test_pool_picks_gpu_with_most_slots_left(run_mod):
    pool = run_mod.GpuBudgetPool({0: 1, 1: 3})
    assert pool.size == 4
    assert [pool.acquire() for _ in range(4)] == [1, 1, 0, 1]   # 0/1 tie → lower index
    pool.release(0)
    assert pool.acquire() == 0


def test_pool_blocks_when_full_and_wakes_on_release(run_mod):
    pool = run_mod.GpuBudgetPool({0: 1})
    pool.acquire()
    got = []
    t = threading.Thread(target=lambda: got.append(pool.acquire()))
    t.start()
    time.sleep(0.2)
    assert got == []
    pool.release(0)
    t.join(5)
    assert got == [0]


def test_pool_never_exceeds_budget_under_threads(run_mod):
    caps = {0: 2, 1: 1}
    pool = run_mod.GpuBudgetPool(caps)
    lock, running, peak = threading.Lock(), {0: 0, 1: 0}, {0: 0, 1: 0}

    def work():
        g = pool.acquire()
        with lock:
            running[g] += 1
            peak[g] = max(peak[g], running[g])
        time.sleep(0.01)
        with lock:
            running[g] -= 1
        pool.release(g)
    threads = [threading.Thread(target=work) for _ in range(30)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert peak == caps


def test_pool_waits_for_memory_only_on_an_idle_gpu(run_mod):
    calls = []
    free = iter([2.0, 9.0])                       # someone else frees memory

    def free_fn(i):
        calls.append(i)
        return next(free)
    pool = run_mod.GpuBudgetPool({0: 2}, log=logging.getLogger("t"), vram_per_sort_gib=8,
                                 baseline_gib={0: 70}, wait_timeout_s=60, poll_s=0.01,
                                 free_fn=free_fn)
    assert pool.acquire() == 0 and calls == [0, 0]
    assert pool.acquire() == 0 and calls == [0, 0]   # budget admits the sibling, no live check


def test_pool_idle_target_is_capped_by_startup_free(run_mod):
    pool = run_mod.GpuBudgetPool({0: 1}, vram_per_sort_gib=8, baseline_gib={0: 7.5})
    assert pool.idle_target_gib(0) == pytest.approx(7.2)   # small GPU: no endless wait
    pool = run_mod.GpuBudgetPool({0: 1}, vram_per_sort_gib=8, baseline_gib={0: 70})
    assert pool.idle_target_gib(0) == 8


def test_pool_wait_times_out_and_proceeds(run_mod):
    pool = run_mod.GpuBudgetPool({0: 1}, log=logging.getLogger("t"), vram_per_sort_gib=8,
                                 baseline_gib={0: 70}, wait_timeout_s=0.05, poll_s=0.01,
                                 free_fn=lambda i: 1.0)
    assert pool.acquire() == 0


def test_pool_acquire_aborts_on_shutdown(run_mod):
    pool = run_mod.GpuBudgetPool({0: 1})
    pool.acquire()
    run_mod._SHUTDOWN.set()
    try:
        with pytest.raises(run_mod.ShutdownRequested):
            pool.acquire()
    finally:
        run_mod._SHUTDOWN.clear()


def test_child_visible_device_maps_through_parent_list(run_mod, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert run_mod.child_visible_device(1) == "1"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert run_mod.child_visible_device(0) == "2" and run_mod.child_visible_device(1) == "3"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abc")
    assert run_mod.child_visible_device(0) == "GPU-abc"


def test_suggested_budget_is_twice_peak_rounded_up(run_mod):
    assert run_mod.suggest_vram_per_sort(4.1) == 9
    assert run_mod.suggest_vram_per_sort(3.0) == 6


# ── SLURM-aware session lock ───────────────────────────────────────────────────

@pytest.fixture
def fake_squeue(tmp_path, monkeypatch):
    def make(stdout="", stderr="", rc=0):
        bin_ = tmp_path / "bin"
        bin_.mkdir(exist_ok=True)
        f = bin_ / "squeue"
        f.write_text(f"#!/bin/bash\nprintf '{stdout}'\nprintf '{stderr}' >&2\nexit {rc}\n")
        f.chmod(0o755)
        monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    return make


@pytest.mark.parametrize("stdout,stderr,rc,gone", [
    ("", "", 0, True),                                          # no longer queued
    ("RUNNING\\n", "", 0, False),
    ("", "slurm_load_jobs error: Invalid job id specified", 1, True),
    ("", "slurm_load_jobs error: Unable to contact slurm controller", 1, False),
])
def test_slurm_job_gone(run_mod, fake_squeue, stdout, stderr, rc, gone):
    fake_squeue(stdout, stderr, rc)
    assert run_mod.slurm_job_gone("42") is gone


def test_slurm_job_gone_without_squeue(run_mod, monkeypatch):
    monkeypatch.setattr(run_mod.shutil, "which", lambda name: None)
    assert run_mod.slurm_job_gone("42") is False


def test_lock_from_ended_slurm_job_on_other_host_is_taken(run_mod, fake_squeue, tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    lock = tmp_path / ".sort.lock"
    lock.write_text(json.dumps({"host": "other-node", "pid": 1, "slurm_job_id": "42"}))
    fake_squeue("RUNNING\\n")
    ok, why = run_mod.acquire_session_lock(lock)
    assert not ok and "other-node" in why
    fake_squeue("")
    ok, _ = run_mod.acquire_session_lock(lock)
    assert ok and json.loads(lock.read_text())["pid"] == os.getpid()


def test_lock_from_other_host_without_job_id_is_kept(run_mod, fake_squeue, tmp_path):
    lock = tmp_path / ".sort.lock"
    lock.write_text(json.dumps({"host": "other-node", "pid": 1}))
    fake_squeue("")
    ok, _ = run_mod.acquire_session_lock(lock)
    assert not ok


def test_lock_from_requeued_same_job_is_taken(run_mod, tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "77")
    lock = tmp_path / ".sort.lock"
    lock.write_text(json.dumps({"host": "other-node", "pid": 1, "slurm_job_id": "77"}))
    ok, _ = run_mod.acquire_session_lock(lock)
    assert ok


# ── SIGTERM: sorts terminated, lock removed, exit 143 ──────────────────────────

SIGTERM_SCRIPT = textwrap.dedent('''
    import importlib.util, multiprocessing as mp, os, signal, sys, threading, time
    from pathlib import Path
    sys.path.insert(0, {repo!r})
    spec = importlib.util.spec_from_file_location("rk", {repo!r} + "/01_run_kilosort4.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

    class Ctx:
        log = __import__("logging").getLogger("t"); tag = "t"

    def fake_sort_session(ctx, job, out):
        # a "sort" process and a worker blocked on a full GPU pool
        proc = mp.get_context("spawn").Process(target=time.sleep, args=(120,))
        proc.start()
        with mod._LIVE_LOCK:
            mod._LIVE_PROCS.add(proc)
        Path({pidfile!r}).write_text(str(proc.pid))
        pool = mod.GpuBudgetPool({{0: 1}}); pool.acquire()
        t = threading.Thread(target=pool.acquire, daemon=True); t.start()
        print("ready", flush=True)
        while True:
            time.sleep(0.1)

    if __name__ == "__main__":
        mod._sort_session = fake_sort_session
        signal.signal(signal.SIGTERM, mod._handle_signal)
        job = {{"session_name": "S", "stream_folder": "P"}}
        try:
            mod.run_session(Ctx(), job, Path({out!r}))
        except mod.ShutdownRequested as exc:
            os._exit(exc.code)
''')


def test_sigterm_terminates_sorts_and_removes_lock(tmp_path):
    out, pidfile = tmp_path / "out", tmp_path / "child.pid"
    script = tmp_path / "s.py"
    script.write_text(SIGTERM_SCRIPT.format(repo=str(REPO), out=str(out), pidfile=str(pidfile)))
    proc = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "ready"
        lock = out / "S" / "P" / ".sort.lock"
        assert lock.exists()
        proc.send_signal(15)
        assert proc.wait(20) == 143
        assert not lock.exists()
        child = int(pidfile.read_text())
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and run_mod_pid_alive(child):
            time.sleep(0.1)
        assert not run_mod_pid_alive(child)
    finally:
        proc.kill()


def run_mod_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # a zombie (terminated, not yet reaped by the dead parent) counts as gone
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except OSError:
        return False


# ── recording.dat written before the GPU slot (decision D9) ────────────────────

@pytest.fixture
def staged_ctx(run_mod, tmp_path):
    pytest.importorskip("spikeinterface")
    def make(keep_dat=True):
        cfg = pc.PipelineConfig(animals=["A"], raw_data_path="/r", output_path=str(tmp_path),
                                keep_recording_dat=keep_dat)
        return run_mod.RunContext(
            cfg=cfg, log=logging.getLogger("t"), params=pc.load_sorting_params(None).params,
            ks4_params={"use_binary_file": True}, gpu_pool=run_mod.GpuBudgetPool({0: 1}),
            baseline_gib={0: 70}, dry_run=False, overwrite=False, tag="t", provenance={})
    return make


def _small_recording():
    import spikeinterface.core as si
    import spikeinterface.preprocessing as sp
    rec = si.generate_recording(num_channels=12, durations=[6.0], seed=1)
    rec.set_channel_groups([0] * 12)
    return sp.bandpass_filter(rec, freq_min=300, freq_max=6000)


def _fake_ks4(monkeypatch, run_mod, seen):
    """Stand-in for the sort child: checks what it gets, writes KS4-like output."""
    def fake(rec, ks_out, params, gpu_idx, chunk_duration, n_threads=2):
        seen["binary"] = rec.binary_compatible_with(time_axis=0, file_paths_length=1)
        seen["file"] = rec.get_binary_description()["file_paths"][0]
        seen["n_threads"] = n_threads
        so = Path(ks_out) / "sorter_output"
        so.mkdir(parents=True)
        (so / "params.py").write_text(f"dat_path = [{seen['file']!r}]\nn_channels_dat = 10\n")
        (so / "spike_times.npy").write_bytes(b"")
        (Path(ks_out) / "spikeinterface_recording.json").write_text("{}")
        return {"status": "ok", "n_units": 3, "sort_s": 1.0}
    monkeypatch.setattr(run_mod, "_run_sorter_isolated", fake)
    monkeypatch.setattr(run_mod, "gpu_free_total_gib", lambda i: (70.0, 80.0))


def test_staged_write_is_byte_identical_to_wrapper_write(run_mod, staged_ctx, tmp_path):
    from spikeinterface.core import write_binary_recording
    rec = _small_recording()
    ref = tmp_path / "ref.dat"
    write_binary_recording(rec, file_paths=[ref], n_jobs=1, chunk_duration="1s")  # as the KS4 wrapper
    staged, secs = run_mod.write_staged_recording(staged_ctx(), rec, tmp_path / "shank0", n_jobs=4)
    raw = run_mod.staging_dir(tmp_path / "shank0") / run_mod._STAGED_RAW
    assert raw.read_bytes() == ref.read_bytes() and secs >= 0
    assert staged.binary_compatible_with(time_axis=0, file_paths_length=1)


@pytest.mark.parametrize("keep_dat", [True, False])
def test_staged_recording_is_sorted_then_moved(run_mod, staged_ctx, tmp_path, monkeypatch, keep_dat):
    seen = {}
    _fake_ks4(monkeypatch, run_mod, seen)
    ctx = staged_ctx(keep_dat)
    rec = _small_recording()
    bad = {"n_total": 12, "n_bad": 2, "method": "m", "channels": {"1": "dead", "5": "noise"}}
    out = tmp_path / "shank0"
    prep = run_mod.prepare_shank(ctx, "0", rec, bad, out, "S", overwrite=False, write_n_jobs=2)
    assert prep["status"] is None and prep["dat_write_s"] >= 0
    staging = run_mod.staging_dir(out)
    assert (staging / run_mod._STAGED_RAW).is_file()

    r = run_mod.sort_shank(ctx, prep, 0)
    assert r["status"] == "completed" and r["attempts"][0]["dat_write_s"] == prep["dat_write_s"]
    assert seen["binary"] and str(staging) in str(seen["file"])     # KS4 read the staged file
    so = out / "kilosort4" / "sorter_output"
    assert not staging.exists()
    if keep_dat:
        assert (so / "recording.dat").stat().st_size == 10 * rec.get_num_samples() * 4
        assert "dat_path = 'recording.dat'" in (so / "params.py").read_text()
    else:
        assert not (so / "recording.dat").exists()
    # provenance describes the raw-based recording (10 good channels), not the staged binary
    prov = json.loads((out / "kilosort4" / "spikeinterface_recording.json").read_text())
    assert "BinaryFolderRecording" not in json.dumps(prov) and prov["class"].endswith("ChannelSliceRecording")


def test_failed_shank_staging_is_released(run_mod, staged_ctx, tmp_path, monkeypatch):
    monkeypatch.setattr(run_mod, "_run_sorter_isolated",
                        lambda *a, **k: {"status": "fail", "error": "boom"})
    monkeypatch.setattr(run_mod, "gpu_free_total_gib", lambda i: (70.0, 80.0))
    ctx = staged_ctx()
    bad = {"n_total": 12, "n_bad": 0, "method": "m", "channels": {}}
    out = tmp_path / "shank0"
    r = run_mod.sort_shank(ctx, run_mod.prepare_shank(ctx, "0", _small_recording(), bad, out, "S",
                                                      overwrite=False), 0)
    assert r["status"] == "failed" and run_mod.staging_dir(out).exists()
    run_mod.release_prep(r)
    assert not run_mod.staging_dir(out).exists() and "_prep" not in r


def test_stale_staging_removed_when_shank_is_complete(run_mod, staged_ctx, tmp_path):
    out = tmp_path / "shank0"
    (out / "kilosort4" / "sorter_output").mkdir(parents=True)
    (out / "kilosort4" / "sorter_output" / "spike_times.npy").write_bytes(b"")
    run_mod.staging_dir(out).mkdir()
    bad = {"n_total": 12, "n_bad": 0, "method": "m", "channels": {}}
    r = run_mod.prepare_shank(staged_ctx(), "0", _small_recording(), bad, out, "S", overwrite=False)
    assert r["status"] == "skipped_existing" and not run_mod.staging_dir(out).exists()
