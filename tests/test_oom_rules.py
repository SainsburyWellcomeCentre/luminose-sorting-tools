"""Decision 1: which OOMs get which retry layer (sorter and VRAM mocked)."""
import logging

import pytest

import pipeline_config as pc


class FakeRec:
    def get_channel_ids(self):
        return [f"CH{i}" for i in range(20)]

    def select_channels(self, ids):
        return self


@pytest.fixture
def ctx_factory(run_mod, tmp_path, monkeypatch):
    def make(free_gib, baseline_gib, shared=False, status="oom"):
        monkeypatch.setattr(run_mod, "gpu_free_total_gib", lambda i: (free_gib, 80.0))
        monkeypatch.setattr(run_mod, "_run_sorter_isolated",
                            lambda *a, **k: {"status": status, "error": "OutOfMemoryError", "n_units": 7})
        cfg = pc.PipelineConfig(animals=["A"], raw_data_path="/r", output_path=str(tmp_path))
        ctx = run_mod.RunContext(
            cfg=cfg, log=logging.getLogger("t"), params=pc.load_sorting_params(None).params,
            ks4_params={}, gpu_pool=run_mod.GpuSlotPool([0]), baseline_gib={0: baseline_gib},
            dry_run=False, overwrite=False, tag="t", provenance={})
        if shared:   # a sibling is running on GPU 0 during the attempt
            ctx.activity.start(0)
        return ctx
    return make


def sort(run_mod, ctx, tmp_path, final=False):
    bad = {"n_total": 20, "n_bad": 0, "method": "m", "channels": {}}
    return run_mod.sort_shank(ctx, "0", FakeRec(), bad, tmp_path / "shank0", "S", 0,
                              overwrite=False, final_attempt=final)


def test_shared_gpu_goes_to_layer1(run_mod, ctx_factory, tmp_path):
    r = sort(run_mod, ctx_factory(60, 70, shared=True), tmp_path)
    assert r["status"] == "oom_deferred" and r["_retry"]["layer1"] is True
    assert r["attempts"][0]["shared_gpu"] is True


def test_alone_at_baseline_fails_without_retry(run_mod, ctx_factory, tmp_path):
    r = sort(run_mod, ctx_factory(69.9, 70), tmp_path)
    assert r["status"] == "failed" and "OOM" in r["error"]


def test_alone_below_baseline_goes_to_layer2_only(run_mod, ctx_factory, tmp_path):
    r = sort(run_mod, ctx_factory(40, 70), tmp_path)
    assert r["status"] == "oom_deferred" and r["_retry"]["layer1"] is False


def test_final_attempt_fails(run_mod, ctx_factory, tmp_path):
    r = sort(run_mod, ctx_factory(40, 70), tmp_path, final=True)
    assert r["status"] == "failed"


def test_success_records_attempt(run_mod, ctx_factory, tmp_path):
    r = sort(run_mod, ctx_factory(70, 70, status="ok"), tmp_path)
    assert r["status"] == "completed" and r["n_units"] == 7
    assert r["attempts"][0]["free_vram_gib_at_start"] == 70
