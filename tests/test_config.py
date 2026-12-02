import datetime as dt

import pytest

import pipeline_config as pc

BASE = "animals: [A1]\nraw_data_path: /raw/{animal}\noutput_path: /out/{animal}\n"


@pytest.mark.parametrize("name,filters,expected", [
    ("A1_task_2026-04-29_10-59-38", [], True),
    ("A1_task_2026-04-29_10-59-38", ["2026-04-29"], True),
    ("A1_task_2026-04-29_10-59-38", ["2026-04-30"], False),
    ("A1_task_2026-04-29_10-59-38", ["A1_task_2026-04-29_10-59-38"], True),
    ("A1_task_2026-04-29_10-59-38", ["A1_task_2026-04-29"], False),  # not a date, not exact
    ("A1_task_2026-04-29_10-59-38", ["2026-04-30", "2026-04-29"], True),
])
def test_session_matches(name, filters, expected):
    assert pc.session_matches(name, filters) is expected


def test_minimal_config_defaults(write):
    cfg = pc.load_config(write("c.yml", BASE))
    assert cfg.animals == ["A1"]
    assert cfg.max_parallel == 0 and cfg.vram_per_sort_gib == 8.0
    assert cfg.max_sorts_per_gpu == 4 and cfg.min_gpu_gib == 5.0
    assert cfg.ram_per_sort_gib == 8.0 and cfg.gpu_wait_timeout_s == 1800.0
    assert cfg.keep_recording_dat is True and cfg.params_file is None
    assert str(cfg.raw_for("A1")) == "/raw/A1" and not cfg.path_is_shared


def test_yaml_dates_are_coerced(write):
    cfg = pc.load_config(write("c.yml", BASE + "sessions:\n  - 2026-04-29\n  - A1_x\n"))
    assert cfg.sessions == ["2026-04-29", "A1_x"]


def test_single_date_session(write):
    cfg = pc.load_config(write("c.yml", BASE + "sessions: 2026-04-29\n"))
    assert cfg.sessions == [dt.date(2026, 4, 29).isoformat()]


def test_slurm_key_ignored_with_notice(write, capsys):
    cfg = pc.load_config(write("c.yml", BASE + "slurm: true\n"))
    assert "ignored" in capsys.readouterr().err
    assert not hasattr(cfg, "slurm")


def test_old_vram_key_is_an_alias_with_notice(write, capsys):
    cfg = pc.load_config(write("c.yml", BASE + "min_free_vram_gib: 12\n"))
    assert cfg.vram_per_sort_gib == 12.0
    assert "renamed to 'vram_per_sort_gib'" in capsys.readouterr().err


def test_old_and_new_vram_key_together_exit(write):
    with pytest.raises(SystemExit, match="vram_per_sort_gib"):
        pc.load_config(write("c.yml", BASE + "min_free_vram_gib: 12\nvram_per_sort_gib: 8\n"))


def test_scheduling_keys_load(write):
    cfg = pc.load_config(write("c.yml", BASE + "vram_per_sort_gib: 6\nmax_sorts_per_gpu: 2\n"
                                "min_gpu_gib: 4\nram_per_sort_gib: 10\ngpu_wait_timeout_s: 60\n"))
    assert (cfg.vram_per_sort_gib, cfg.max_sorts_per_gpu, cfg.min_gpu_gib,
            cfg.ram_per_sort_gib, cfg.gpu_wait_timeout_s) == (6.0, 2, 4.0, 10.0, 60.0)


@pytest.mark.parametrize("text", [
    "raw_data_path: /r\noutput_path: /o\n",          # no animals
    "animals: []\nraw_data_path: /r\noutput_path: /o\n",
    BASE + "max_paralel: 2\n",                          # typo → unknown key
    BASE + "vram_per_sort_gib: lots\n",                 # not a number
    BASE + "max_sorts_per_gpu: 0\n",                    # below minimum
    BASE + "max_parallel: -1\n",
])
def test_bad_configs_exit(write, text):
    with pytest.raises(SystemExit):
        pc.load_config(write("c.yml", text))


def test_params_file_relative_to_config(write, tmp_path):
    cfg = pc.load_config(write("proj/c.yml", BASE + "params_file: my_params.yml\n"))
    assert cfg.params_file == (tmp_path / "proj" / "my_params.yml").resolve()


def test_shared_path_filters_by_animal_prefix(tmp_path):
    for d in ("A1_s1", "A2_s1", "A1_s2", "notes"):
        (tmp_path / d).mkdir()
    (tmp_path / "file.txt").write_text("")
    cfg = pc.PipelineConfig(animals=["A1", "A2"], raw_data_path=str(tmp_path), output_path="/o")
    assert [d.name for d in pc.iter_session_dirs(cfg, "A1", [])] == ["A1_s1", "A1_s2"]
    assert [d.name for d in pc.iter_session_dirs(cfg, "A1", ["A1_s2"])] == ["A1_s2"]


def test_short_session():
    assert pc.short_session("A1_task_2026", "A1") == "task_2026"
    assert pc.short_session("B_task", "A1") == "B_task"


def test_stream_filter_and_task_key():
    job = {"animal": "A1", "session_name": "A1_s1", "stream_folder": "Neuropix-PXI-100.ProbeA",
           "stream_name": "Record Node 101#Neuropix-PXI-100.ProbeA"}
    assert pc.stream_matches(job, None)
    assert pc.stream_matches(job, "Neuropix-PXI-100.ProbeA")
    assert pc.stream_matches(job, "Record Node 101#Neuropix-PXI-100.ProbeA")
    assert not pc.stream_matches(job, "Neuropix-PXI-100.ProbeB")
    assert pc.task_key(job) == "A1/A1_s1/Neuropix-PXI-100.ProbeA"


@pytest.mark.parametrize("name,expected", [
    ("Record Node 103#Neuropix-PXI-110.ProbeA", True),   # PXI basestation
    ("Neuropix-PXI-100.ProbeB", True),
    ("Record Node 105#OneBox-100.ProbeA", True),          # OneBox
    ("OneBox-100.ProbeD", True),
    ("Record Node 105#OneBox-100.OneBox-ADC", False),     # OneBox analog inputs
    ("Record Node 103#NI-DAQmx-102.PXIe-6341", False),    # NI-DAQ sync card
    ("Neuropix-PXI-100.ProbeA-LFP", False),               # NP1.0 split streams
    ("Neuropix-PXI-100.ProbeA-AP", False),
    ("Rhythm Data", False),
    ("MyNeuropix-PXI-100.ProbeA", False),
])
def test_is_probe_stream(name, expected):
    assert pc.is_probe_stream(name) is expected


@pytest.mark.parametrize("streams,folders", [
    # PXI + NI-DAQ rig
    (["NI-DAQmx-102.PXIe-6341", "Neuropix-PXI-110.ProbeA"], ["Neuropix-PXI-110.ProbeA"]),
    # OneBox rig
    (["OneBox-100.OneBox-ADC", "OneBox-100.ProbeA"], ["OneBox-100.ProbeA"]),
    (["OneBox-100.OneBox-ADC", "OneBox-100.ProbeA", "OneBox-100.ProbeB"],
     ["OneBox-100.ProbeA", "OneBox-100.ProbeB"]),
    (["NI-DAQmx-102.PXIe-6341"], []),
])
def test_discover_jobs_pxi_and_onebox(tmp_path, monkeypatch, capsys, streams, folders):
    import spikeinterface.extractors as se

    node = tmp_path / "A1" / "A1_s1" / "Record Node 105"
    node.mkdir(parents=True)

    def fake_get_neo_streams(fmt, path):
        assert fmt == "openephysbinary" and path == str(node)
        names = [f"Record Node 105#{s}" for s in streams]
        return names, [str(i) for i in range(len(names))]

    monkeypatch.setattr(se, "get_neo_streams", fake_get_neo_streams)
    cfg = pc.PipelineConfig(animals=["A1"], raw_data_path=str(tmp_path / "{animal}"), output_path="/o")
    jobs = pc.discover_jobs(cfg, "A1", [])
    assert [j["stream_folder"] for j in jobs] == folders
    for j in jobs:
        assert j["stream_name"] == f"Record Node 105#{j['stream_folder']}"
        assert j["record_node_dir"] == str(node)
        assert pc.task_key(j) == f"A1/A1_s1/{j['stream_folder']}"
        assert pc.session_out_dir(pc.Path("/o"), j) == pc.Path("/o/A1_s1") / j["stream_folder"]
    err = capsys.readouterr().err
    assert ("no Neuropixels probe stream" in err) is (not folders)


def test_available_cpus_respects_affinity(monkeypatch):
    monkeypatch.setattr(pc.os, "sched_getaffinity", lambda pid: {0, 1, 2}, raising=False)
    assert pc.available_cpus() == 3


def test_available_ram_uses_slurm_mem(monkeypatch):
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "4096")
    ram = pc.available_ram_gib()
    assert ram is not None and ram <= 4.0
