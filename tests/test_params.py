import pytest

import pipeline_config as pc

KS = {"nblocks", "Th_universal", "Th_learned", "torch_device", "do_CAR", "batch_size",
      "clear_cache", "save_extra_vars", "use_binary_file", "skip_kilosort_preprocessing",
      "cluster_downsampling", "max_cluster_subset", "delete_recording_dat", "n_jobs"}


def test_deep_merge_keeps_siblings():
    base = {"a": {"x": 1, "y": {"z": 2, "w": 3}}, "b": 1}
    out = pc.deep_merge(base, {"a": {"y": {"z": 9}}})
    assert out == {"a": {"x": 1, "y": {"z": 9, "w": 3}}, "b": 1}
    assert base["a"]["y"]["z"] == 2  # input untouched


def test_default_file_loads_and_validates():
    sp = pc.load_sorting_params(None, None, KS)
    assert sp.params["kilosort4"]["nblocks"] == 5
    assert "cluster_downsampling" not in sp.params["kilosort4"]
    assert sp.params["preprocessing"]["bad_channels"]["method"] == "coherence+psd"
    assert sp.user_quality_overrides == {}


def test_run_config_params_file_merges(write):
    pf = write("p.yml", "kilosort4:\n  nblocks: 1\npreprocessing:\n  bad_channels:\n    seed: 7\n")
    cfg = pc.PipelineConfig(animals=["A"], raw_data_path="/r", output_path="/o", params_file=pf)
    sp = pc.load_sorting_params(cfg, None, KS)
    assert sp.params["kilosort4"]["nblocks"] == 1
    assert sp.params["kilosort4"]["Th_learned"] == 8
    assert sp.params["preprocessing"]["bad_channels"] == {"method": "coherence+psd", "seed": 7}
    assert sp.sources[-1] == pf


def test_cli_params_replaces_run_config_file(write):
    pf = write("p.yml", "kilosort4:\n  nblocks: 1\n")
    cli = write("cli.yml", "kilosort4:\n  Th_learned: 7\n")
    cfg = pc.PipelineConfig(animals=["A"], raw_data_path="/r", output_path="/o", params_file=pf)
    sp = pc.load_sorting_params(cfg, cli, KS)
    assert sp.params["kilosort4"]["nblocks"] == 5 and sp.params["kilosort4"]["Th_learned"] == 7


def test_unknown_ks4_key_lists_valid_keys(write):
    with pytest.raises(SystemExit, match=r"(?s)nblock.*Valid keys"):
        pc.load_sorting_params(None, write("p.yml", "kilosort4:\n  nblock: 1\n"), KS)


@pytest.mark.parametrize("text", [
    "kilosort4:\n  delete_recording_dat: false\n",
    "kilosort4:\n  n_jobs: 4\n",
    "preprocesing:\n  phase_shift: false\n",
    "preprocessing:\n  bad_channel_filter:\n    low: 1\n",
    "spikeinterface:\n  workers: 2\n",
])
def test_rejected_params(write, text):
    with pytest.raises(SystemExit):
        pc.load_sorting_params(None, write("p.yml", text), KS)


def test_quality_override_is_reported(write):
    sp = pc.load_sorting_params(None, write("p.yml", "kilosort4:\n  cluster_downsampling: 40\n"), KS)
    assert sp.user_quality_overrides == {"cluster_downsampling": 40}


def test_missing_params_file_exits(tmp_path):
    with pytest.raises(SystemExit):
        pc.load_sorting_params(None, tmp_path / "nope.yml", KS)
