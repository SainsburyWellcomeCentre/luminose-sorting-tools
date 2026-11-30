"""
Load a sorted shank back into SpikeInterface for curation or analysis.

    from curation import load_shank
    recording, sorting = load_shank("/path/to/derivatives/ANIMAL01/kilosort4/<session>/<stream>/shank0")

The recording comes from `sorter_output/recording.dat` when it was kept
(`keep_recording_dat: true`), otherwise it is rebuilt lazily from the raw
data via `kilosort4/spikeinterface_recording.json`. If the raw data moved
since sorting, pass `path_map={"/old/prefix": "/new/prefix"}`.

The sorting keeps Kilosort's `KSLabel` property (from cluster_KSLabel.tsv).
Only SpikeInterface is imported; no torch.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path


def _read_params_py(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" not in line:
            continue
        key, val = (s.strip() for s in line.split("=", 1))
        try:
            out[key] = ast.literal_eval(val)
        except (ValueError, SyntaxError):
            out[key] = val
    return out


def _remap(obj, path_map: dict[str, str]):
    if isinstance(obj, dict):
        return {k: _remap(v, path_map) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_remap(v, path_map) for v in obj]
    if isinstance(obj, str):
        for old, new in path_map.items():
            if obj.startswith(old):
                return new + obj[len(old):]
    return obj


def load_recording(shank_dir: str | Path, path_map: dict[str, str] | None = None):
    """The exact recording Kilosort4 sorted (bad channels removed)."""
    import spikeinterface.core as si

    ks_dir = Path(shank_dir) / "kilosort4"
    so = ks_dir / "sorter_output"
    dat = so / "recording.dat"
    rec_json = ks_dir / "spikeinterface_recording.json"

    lazy = None
    if rec_json.is_file():
        d = json.loads(rec_json.read_text())
        if path_map:
            d = _remap(d, path_map)
        lazy = si.load(d, base_folder=ks_dir)

    if dat.is_file():
        p = _read_params_py(so / "params.py")
        rec = si.read_binary(dat, sampling_frequency=p["sample_rate"],
                             dtype=p.get("dtype", "int16"),
                             num_channels=p["n_channels_dat"],
                             file_offset=p.get("offset", 0))
        if lazy is not None and lazy.get_num_channels() == rec.get_num_channels():
            # carry over channel ids, gains, probe geometry
            rec = rec.rename_channels(lazy.get_channel_ids())
            if lazy.has_scaleable_traces():
                rec.set_channel_gains(lazy.get_channel_gains())
                rec.set_channel_offsets(lazy.get_channel_offsets())
            if lazy.has_probe():
                rec = rec.set_probegroup(lazy.get_probegroup())
        return rec
    if lazy is None:
        raise FileNotFoundError(f"Neither {dat} nor {rec_json} exists")
    return lazy


def load_sorting(shank_dir: str | Path):
    import spikeinterface.extractors as se
    return se.read_kilosort(Path(shank_dir) / "kilosort4" / "sorter_output", keep_good_only=False)


def load_shank(shank_dir: str | Path, path_map: dict[str, str] | None = None):
    """(recording, sorting) for one `shank<N>/` output folder."""
    return load_recording(shank_dir, path_map), load_sorting(shank_dir)
