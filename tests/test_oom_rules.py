"""Decision 1: which OOMs get which retry layer (sorter and VRAM mocked)."""
import logging
from datetime import datetime

import pytest

import pipeline_config as pc


class FakeRec:
    def get_channel_ids(self):
        return [f"CH{i}" for i in range(20)]

    def select_channels(self, ids):
        return self


@pytest.fixture
def ctx_factory(run_mod, tmp_path, monkeypatch):
    def make(free_gib, baseline_gib, shared=False, status="oom", extra=None, keep_dat=True):
        monkeypatch.setattr(run_mod, "gpu_free_total_gib", lambda i: (free_gib, 80.0))
        res = {"status": status, "error": "OutOfMemoryError", "n_units": 7, **(extra or {})}
        monkeypatch.setattr(run_mod, "_run_sorter_isolated", lambda *a, **k: dict(res))
        cfg = pc.PipelineConfig(animals=["A"], raw_data_path="/r", output_path=str(tmp_path),
                                keep_recording_dat=keep_dat)
        # use_binary_file False: no staged write (that path is tested in test_runtime).
        ctx = run_mod.RunContext(
            cfg=cfg, log=logging.getLogger("t"), params=pc.load_sorting_params(None).params,
            ks4_params={"use_binary_file": False}, gpu_pool=run_mod.GpuBudgetPool({0: 1}),
            baseline_gib={0: baseline_gib}, dry_run=False, overwrite=False, tag="t", provenance={})
        if shared:   # a sibling is running on GPU 0 during the attempt
            ctx.activity.start(0)
        return ctx
    return make


def sort(run_mod, ctx, tmp_path, final=False):
    bad = {"n_total": 20, "n_bad": 0, "method": "m", "channels": {}}
    prep = run_mod.prepare_shank(ctx, "0", FakeRec(), bad, tmp_path / "shank0", "S", overwrite=False)
    assert prep["status"] is None and "_prep" in prep
    return run_mod.sort_shank(ctx, prep, 0, final_attempt=final)


def test_shared_gpu_goes_to_layer1(run_mod, ctx_factory, tmp_path):
    r = sort(run_mod, ctx_factory(60, 70, shared=True), tmp_path)
    assert r["status"] == "oom_deferred" and r["_retry"]["layer1"] is True
    assert r["attempts"][0]["shared_gpu"] is True
    assert "_prep" in r                    # kept for the retry (no rewrite)


def test_alone_at_baseline_fails_without_retry(run_mod, ctx_factory, tmp_path):
    r = sort(run_mod, ctx_factory(69.9, 70), tmp_path)
    assert r["status"] == "failed" and "OOM" in r["error"]


def test_alone_below_baseline_goes_to_layer2_only(run_mod, ctx_factory, tmp_path):
    r = sort(run_mod, ctx_factory(40, 70), tmp_path)
    assert r["status"] == "oom_deferred" and r["_retry"]["layer1"] is False


def test_final_attempt_fails(run_mod, ctx_factory, tmp_path):
    r = sort(run_mod, ctx_factory(40, 70), tmp_path, final=True)
    assert r["status"] == "failed"


def test_retry_appends_attempt_with_same_prep(run_mod, ctx_factory, tmp_path):
    ctx = ctx_factory(60, 70, shared=True)
    first = sort(run_mod, ctx, tmp_path)
    ctx.activity = run_mod.GpuActivity()       # retry runs alone
    second = run_mod.sort_shank(ctx, first, 0)
    assert len(second["attempts"]) == 2 and second["_prep"] is first["_prep"]


def test_success_records_attempt_and_measurements(run_mod, ctx_factory, tmp_path):
    extra = {"sort_s": 12.5, "peak_vram_gib": 3.9, "peak_vram_source": "nvidia-smi",
             "peak_rss_gib": 6.1, "peak_torch_reserved_gib": 3.2}
    before = datetime.now().replace(microsecond=0)
    r = sort(run_mod, ctx_factory(70, 70, status="ok", extra=extra), tmp_path)
    assert r["status"] == "completed" and r["n_units"] == 7 and "_prep" not in r
    a = r["attempts"][0]
    assert a["free_vram_gib_at_start"] == 70
    for k, v in extra.items():
        assert a[k] == v
    # `started` is taken before the sort, so it is not after the completion time
    assert datetime.fromisoformat(a["started"]) >= before
    assert a["started"] <= r["completed_at"]


def test_started_is_taken_before_the_sort(run_mod, ctx_factory, tmp_path, monkeypatch):
    ctx = ctx_factory(70, 70, status="ok")
    seen = {}

    def slow_sort(*a, **k):
        seen["during"] = datetime.now().isoformat(timespec="seconds")
        return {"status": "ok", "n_units": 1}
    monkeypatch.setattr(run_mod, "_run_sorter_isolated", slow_sort)
    r = sort(run_mod, ctx, tmp_path)
    assert r["attempts"][0]["started"] <= seen["during"]


def test_skips_happen_before_the_gpu(run_mod, ctx_factory, tmp_path):
    ctx = ctx_factory(70, 70)
    bad = {"n_total": 20, "n_bad": 15, "method": "m",
           "channels": {f"CH{i}": "dead" for i in range(15)}}
    r = run_mod.prepare_shank(ctx, "0", FakeRec(), bad, tmp_path / "shank0", "S", overwrite=False)
    assert r["status"] == "skipped_too_few_channels" and "_prep" not in r
    ctx.dry_run = True
    bad["n_bad"], bad["channels"] = 0, {}
    r = run_mod.prepare_shank(ctx, "0", FakeRec(), bad, tmp_path / "shank0", "S", overwrite=False)
    assert r["status"] == "dry_run"
