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
  sessions:       list[str] = [] — optional filter; entries may be either a
                                   full session folder name (exact match) or
                                   a `YYYY-MM-DD` date (substring match against
                                   the session name).  Empty = all sessions.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
from dataclasses import dataclass, field
from pathlib import Path


_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def session_matches(session_name: str, filters: list[str]) -> bool:
    """Return True if `session_name` passes the filter list.

    Each filter entry is auto-classified:
      - `YYYY-MM-DD` (e.g. `2026-04-29`) → substring match against the
        session name; matches any session recorded on that calendar day.
      - any other string → exact match against the session folder name.

    An empty filter list disables filtering (always returns True).
    """
    if not filters:
        return True
    for rule in filters:
        if _DATE_RE.match(rule):
            if rule in session_name:
                return True
        elif rule == session_name:
            return True
    return False


@dataclass
class PipelineConfig:
    animals:        list[str]
    raw_data_path:  str
    output_path:    str
    slurm:          bool = False
    max_parallel:   int = 0
    sessions:       list[str] = field(default_factory=list)
    config_path:    Path | None = None

    def raw_for(self, animal: str) -> Path:
        return Path(self.raw_data_path.format(animal=animal))

    def output_for(self, animal: str) -> Path:
        return Path(self.output_path.format(animal=animal))

    def session_passes_filter(self, session_name: str) -> bool:
        """True if `session_name` passes `self.sessions` (date or fullname)."""
        return session_matches(session_name, self.sessions)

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

    sessions_raw = raw.get("sessions", []) or []
    if isinstance(sessions_raw, (str, _dt.date)):
        sessions_raw = [sessions_raw]
    if not isinstance(sessions_raw, list):
        raise SystemExit(f"{path}: 'sessions' must be a string or list of strings")
    # YAML auto-parses bare `YYYY-MM-DD` entries as `datetime.date`; coerce
    # them back to ISO strings so users don't have to quote dates.
    sessions_coerced: list[str] = []
    for s in sessions_raw:
        if isinstance(s, _dt.datetime):
            sessions_coerced.append(s.date().isoformat())
        elif isinstance(s, _dt.date):
            sessions_coerced.append(s.isoformat())
        elif isinstance(s, str) and s:
            sessions_coerced.append(s)
        else:
            raise SystemExit(
                f"{path}: every entry in 'sessions' must be a non-empty string "
                f"or a YYYY-MM-DD date (got {type(s).__name__}: {s!r})"
            )

    return PipelineConfig(
        animals       = list(animals),
        raw_data_path = str(raw["raw_data_path"]),
        output_path   = str(raw["output_path"]),
        slurm         = bool(raw.get("slurm", False)),
        max_parallel  = int(raw.get("max_parallel", 0)),
        sessions      = sessions_coerced,
        config_path   = path,
    )
