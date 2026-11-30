import pytest

import pipeline_config as pc

GIB = pc.GIB
SHANKS = {"0": 96, "1": 96, "2": 96, "3": 96}


def test_disk_all_pending_keep_dat():
    need = pc.estimate_job_bytes(400 * GIB, SHANKS, 384, set(), True)
    assert need == pytest.approx(400 * GIB * 1.1, rel=1e-9)


def test_disk_skips_completed_shanks():
    need = pc.estimate_job_bytes(400 * GIB, SHANKS, 384, {"0", "1", "2"}, True)
    assert need == pytest.approx(100 * GIB * 1.1, rel=1e-9)


def test_disk_without_keep_dat_counts_concurrent_only():
    assert pc.estimate_job_bytes(400 * GIB, SHANKS, 384, set(), False, 1) == pytest.approx(110 * GIB, rel=1e-9)
    assert pc.estimate_job_bytes(400 * GIB, SHANKS, 384, set(), False, 2) == pytest.approx(220 * GIB, rel=1e-9)


def test_disk_nothing_pending():
    assert pc.estimate_job_bytes(400 * GIB, SHANKS, 384, set(SHANKS), True) == 0


def _gpus(*free):
    return [{"index": i, "free_gib": f, "total_gib": 80.0} for i, f in enumerate(free)]


def test_auto_one_slot_per_qualifying_gpu():
    slots, _, warning = pc.select_gpu_slots(_gpus(70, 9, 30), 0, 10)
    assert slots == [0, 2] and warning is None


def test_auto_none_qualify_uses_most_free_and_warns():
    slots, _, warning = pc.select_gpu_slots(_gpus(9.4, 9.6), 0, 10)
    assert slots == [1] and "9.6 GiB" in warning


def test_max_parallel_one_picks_most_free():
    slots, _, _ = pc.select_gpu_slots(_gpus(5, 20, 10), 1, 10)
    assert slots == [1]


def test_max_parallel_round_robin_most_free_first():
    slots, _, _ = pc.select_gpu_slots(_gpus(5, 20), 3, 10)
    assert slots == [1, 0, 1]


def test_no_gpus_raises():
    with pytest.raises(RuntimeError):
        pc.select_gpu_slots([], 0, 10)


def test_shank_complete(tmp_path):
    assert not pc.shank_complete(tmp_path)
    so = tmp_path / "kilosort4" / "sorter_output"
    so.mkdir(parents=True)
    (so / "spike_times.npy").write_bytes(b"")
    assert pc.shank_complete(tmp_path)
