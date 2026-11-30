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
    assert cfg.max_parallel == 0 and cfg.min_free_vram_gib == 10.0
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


@pytest.mark.parametrize("text", [
    "raw_data_path: /r\noutput_path: /o\n",          # no animals
    "animals: []\nraw_data_path: /r\noutput_path: /o\n",
    BASE + "max_paralel: 2\n",                          # typo → unknown key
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
