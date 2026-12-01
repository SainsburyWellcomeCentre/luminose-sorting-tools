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


def _cfg(**kw):
    return pc.PipelineConfig(animals=["A"], raw_data_path="/r", output_path="/o", **kw)


BIG_HOST = dict(cpus=48, ram_gib=120.0)


# Free GPU memory at start-up → shanks at a time, with defaults (budget 8 GiB,
# max 4 per GPU, min 5 GiB). From docs/scheduling decisions D1/D2.
@pytest.mark.parametrize("free,slots", [
    (71.0, 4), (47.0, 4), (23.5, 2), (15.5, 1), (9.5, 1), (7.6, 1), (5.8, 1),
])
def test_auto_slots_per_gpu_size(free, slots):
    plan = pc.plan_capacity(_gpus(free), cfg=_cfg(), **BIG_HOST)
    assert plan.per_gpu == {0: slots} and plan.binding == "gpu"


def test_two_small_gpus_get_one_slot_each():
    plan = pc.plan_capacity(_gpus(7.6, 7.6), cfg=_cfg(), **BIG_HOST)
    assert plan.per_gpu == {0: 1, 1: 1}


def test_gpu_below_min_gets_no_slot():
    plan = pc.plan_capacity(_gpus(70, 3.5), cfg=_cfg(), **BIG_HOST)
    assert plan.per_gpu == {0: 4}


def test_no_gpu_fits_names_the_gpus():
    with pytest.raises(pc.CapacityError, match=r"GPU 0 has 3.8 GiB free"):
        pc.plan_capacity(_gpus(3.8), cfg=_cfg(), **BIG_HOST)


def test_no_devices():
    with pytest.raises(pc.CapacityError):
        pc.plan_capacity([], cfg=_cfg(), **BIG_HOST)


def test_small_gpu_warns_once_and_says_no_lowering():
    plan = pc.plan_capacity(_gpus(7.6), cfg=_cfg(), **BIG_HOST)
    assert len(plan.warnings) == 1
    assert "one at a time" in plan.warnings[0] and "never lowered" in plan.warnings[0]
    assert pc.plan_capacity(_gpus(23.5), cfg=_cfg(), **BIG_HOST).warnings == []


def test_cpu_caps_total():
    plan = pc.plan_capacity(_gpus(71), cpus=4, ram_gib=120.0, cfg=_cfg())
    assert plan.total == 2 and plan.binding == "cpu" and "CPU" in plan.note


def test_ram_caps_total_and_takes_from_largest_gpu():
    # (26 - 2) // 8 = 3 sorts fit in RAM; GPUs offer 4 + 2.
    plan = pc.plan_capacity(_gpus(71, 23.5), cpus=48, ram_gib=26.0, cfg=_cfg())
    assert plan.binding == "ram" and plan.per_gpu == {0: 2, 1: 1}


def test_unknown_ram_does_not_cap():
    plan = pc.plan_capacity(_gpus(71), cpus=48, ram_gib=None, cfg=_cfg())
    assert plan.total == 4


def test_budget_and_max_per_gpu_are_configurable():
    assert pc.plan_capacity(_gpus(71), cfg=_cfg(vram_per_sort_gib=12), **BIG_HOST).total == 4
    assert pc.plan_capacity(_gpus(47), cfg=_cfg(vram_per_sort_gib=12), **BIG_HOST).total == 3
    assert pc.plan_capacity(_gpus(71), cfg=_cfg(max_sorts_per_gpu=8), **BIG_HOST).total == 8


def test_threads_per_sort():
    assert pc.plan_capacity(_gpus(71), cfg=_cfg(), **BIG_HOST).threads_per_sort == 12
    assert pc.plan_capacity(_gpus(71), cpus=4, ram_gib=120.0, cfg=_cfg()).threads_per_sort == 2


def test_max_parallel_override_is_exact_round_robin():
    plan = pc.plan_capacity(_gpus(5, 20), cfg=_cfg(max_parallel=3), **BIG_HOST)
    assert plan.per_gpu == {0: 1, 1: 2} and plan.binding == "user" and plan.total == 3


def test_max_parallel_one_picks_most_free():
    plan = pc.plan_capacity(_gpus(5, 20, 10), cfg=_cfg(max_parallel=1), **BIG_HOST)
    assert plan.per_gpu == {1: 1}


def test_max_parallel_override_warns_but_keeps_n():
    plan = pc.plan_capacity(_gpus(20), cpus=48, ram_gib=10.0, cfg=_cfg(max_parallel=4))
    assert plan.total == 4
    assert any("RAM" in w for w in plan.warnings) and any("GPU 0" in w for w in plan.warnings)


def test_staged_files_counts_write_ahead():
    assert pc.staged_files_at_once(4) == 5 and pc.staged_files_at_once(1) == 2


def test_shank_complete(tmp_path):
    assert not pc.shank_complete(tmp_path)
    so = tmp_path / "kilosort4" / "sorter_output"
    so.mkdir(parents=True)
    (so / "spike_times.npy").write_bytes(b"")
    assert pc.shank_complete(tmp_path)
