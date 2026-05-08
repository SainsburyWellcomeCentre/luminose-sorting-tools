"""
Pipeline configuration loader.

Shared by 00_check_environment.py and 01_run_kilosort4.py so the two entry
points read the same schema from the same loader.  Lightweight on purpose —
no torch / spikeinterface imports — so importing this module from the env
check stays fast.

Schema (see config.example.yml):
  animals:        list[str]    — required, animals to process
  raw_data_path:  str          — required, may contain `{animal}`
  output_path:    str          — required, may contain `{animal}`
  slurm:          bool = False — true on SWC HPC, false on local workstation
  max_parallel:   int  = 0     — 0 = auto VRAM-aware, N > 0 = user override
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class PipelineConfig:
    animals:        list[str]
    raw_data_path:  str
    output_path:    str
    slurm:          bool = False
    max_parallel:   int = 0
    config_path:    Path | None = None

    def raw_for(self, animal: str) -> Path:
        return Path(self.raw_data_path.format(animal=animal))

    def output_for(self, animal: str) -> Path:
        return Path(self.output_path.format(animal=animal))

    @property
    def path_is_shared(self) -> bool:
        # If raw_data_path doesn't substitute {animal}, multiple animals
        # share one root and discovery must filter by `{animal}_*` prefix
        # to avoid re-processing the same sessions for each animal.
        return "{animal}" not in self.raw_data_path


def _load_config_file(path: Path) -> dict:
    text = path.read_text()
    suffix = path.suffix.lower()
    if suffix in (".yml", ".yaml"):
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise SystemExit(
                f"PyYAML is required to read {path.name}.  "
                f"Install it (`pip install pyyaml`) or convert the config to JSON."
            ) from exc
        return yaml.safe_load(text) or {}
    if suffix == ".json":
        return json.loads(text)
    # Unknown extension — try YAML first if available, else JSON.
    try:
        import yaml  # type: ignore
        return yaml.safe_load(text) or {}
    except ImportError:
        return json.loads(text)


def load_config(path_str: str) -> PipelineConfig:
    path = Path(path_str).expanduser().resolve()
    if not path.exists():
        raise SystemExit(f"Config file not found: {path}")
    if not path.is_file():
        raise SystemExit(f"Config path is not a file: {path}")

    raw = _load_config_file(path)
    if not isinstance(raw, dict):
        raise SystemExit(f"{path}: top-level must be a mapping")

    missing = [k for k in ("animals", "raw_data_path", "output_path") if k not in raw]
    if missing:
        raise SystemExit(f"{path}: missing required keys: {missing}")

    animals = raw["animals"]
    if isinstance(animals, str):
        animals = [animals]
    if not isinstance(animals, list) or not animals:
        raise SystemExit(f"{path}: 'animals' must be a non-empty string or list of strings")
    if not all(isinstance(a, str) and a for a in animals):
        raise SystemExit(f"{path}: every entry in 'animals' must be a non-empty string")

    return PipelineConfig(
        animals       = list(animals),
        raw_data_path = str(raw["raw_data_path"]),
        output_path   = str(raw["output_path"]),
        slurm         = bool(raw.get("slurm", False)),
        max_parallel  = int(raw.get("max_parallel", 0)),
        config_path   = path,
    )
