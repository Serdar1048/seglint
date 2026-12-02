"""Configuration: seglint.toml or [tool.seglint] in pyproject.toml (CLI flags override)."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


class ConfigError(Exception):
    """Invalid or unreadable configuration."""


@dataclass
class Thresholds:
    speckle_max_area_frac: float = 0.0001
    max_components_per_class: int = 10
    near_dup_hamming: int = 6  # pHash; was 4 (spec default), see docs/checks.md (L002)
    near_dup_dhash_hamming: int = 8  # dHash confirmation of a pHash candidate pair
    # a match after a flip/rotation (7 extra chances for a coincidence) needs tighter limits
    near_dup_dihedral_hamming: int = 4
    near_dup_dihedral_dhash_hamming: int = 4
    # tight limits = tier "near_identical" (L002 WARNING, L003 ERROR, L004 runs on these only);
    # pairs within the limits above but not these are tier "similar" (L002 INFO, L003 WARNING)
    near_identical_hamming: int = 4
    near_identical_dhash_hamming: int = 4
    near_identical_dihedral_hamming: int = 2
    near_identical_dihedral_dhash_hamming: int = 4
    mask_iou_warn: float = 0.5  # L004: IoU below this is a WARNING (provisional)
    mask_iou_info: float = 0.9  # L004: IoU below this (and >= warn) is an INFO
    jagged_mad_z: float = 10.0
    small_hole_max_area_frac: float = 0.0005
    speckle_warn_count: int = 3
    small_hole_warn_area_frac: float = 0.002  # was small_hole_warn_count = 1000 (provisional)
    rare_class_pixel_frac: float = 0.0003
    resolution_mad_z: float = 5.0
    resolution_min_rel_dev: float = 0.5
    split_drift_z: float = 5.0
    split_drift_min_tv: float = 0.03
    min_split_samples: int = 30
    # T005/T006 (absolute, fixed): foreground share of the whole image
    near_empty_info_frac: float = 0.001  # 0 < share < this: INFO (near-empty)
    near_empty_warn_frac: float = 0.0001  # 0 < share < this: WARNING
    full_mask_info_frac: float = 0.95  # share >= this: INFO (mask covers almost the whole image)
    full_mask_warn_frac: float = 0.99  # share >= this: WARNING
    # R001-R004 (relative to the dataset): normal range = median +- k * scaled MAD
    relative_k: float = 3.5  # the one global knob (3.5 = conventional modified-z cut-off)
    relative_k_area_frac: float = 0.0  # per-check override of relative_k (0 = use relative_k)
    relative_k_position: float = 0.0
    relative_k_shape: float = 0.0
    relative_k_object_count: float = 0.0
    relative_k_holes: float = 0.0  # G003 relative tier
    relative_k_speckles: float = 0.0  # G002 relative tier
    relative_warn_factor: float = 2.0  # WARNING instead of INFO beyond this many times k
    relative_min_scale_log: float = 0.2  # floor of the scale of log-transformed measures
    relative_min_scale_unit: float = 0.03  # floor of the scale of measures in [0, 1]
    min_class_samples: int = 30  # fewer samples of a class: fall back to all-class statistics
    min_relative_samples: int = 50  # fewer samples in the dataset: relative checks are skipped
    # class id -> overrides of the fields above
    per_class: dict[int, dict[str, Any]] = field(default_factory=dict)

    def for_class(self, class_id: int, name: str) -> Any:
        return self.per_class.get(class_id, {}).get(name, getattr(self, name))


@dataclass
class Config:
    ignore_index: int = 255
    mask_suffix: str = ""
    classes: dict[int, str] = field(default_factory=dict)
    binary: bool = False
    palette: dict[tuple[int, int, int], int] = field(default_factory=dict)
    allow_empty_masks: bool = False
    # Class id treated as background by T001 and the G checks (-1 = no background class).
    background_index: int = 0
    # Component analysis runs on masks downscaled (nearest-neighbour) so the longer side is at
    # most this many pixels; 0 disables downscaling. Areas stay relative, see docs/checks.md.
    analysis_max_side: int = 1024
    thresholds: Thresholds = field(default_factory=Thresholds)

    @property
    def known_classes(self) -> set[int] | None:
        """Declared class ids, or None when no class list was configured."""
        return set(self.classes) if self.classes else None


def parse_classes(raw: Any) -> dict[int, str]:
    if isinstance(raw, list):
        return {i: str(n) for i, n in enumerate(raw)}
    if not isinstance(raw, dict):
        raise ConfigError("'classes' must be a table or list")
    try:
        return {int(k): str(v) for k, v in raw.items()}
    except ValueError as e:
        raise ConfigError(f"invalid class id in 'classes': {e}") from e


def parse_palette(raw: Any) -> dict[tuple[int, int, int], int]:
    """Palette JSON: {"0": [0,0,0], ...} (class -> rgb) or {"r,g,b": class}."""
    if not isinstance(raw, dict):
        raise ConfigError("palette must be a JSON object")
    out: dict[tuple[int, int, int], int] = {}
    try:
        for k, v in raw.items():
            if isinstance(v, list):
                out[tuple(int(c) for c in v)] = int(k)  # type: ignore[assignment]
            else:
                out[tuple(int(c) for c in k.split(","))] = int(v)  # type: ignore[assignment]
    except (ValueError, TypeError) as e:
        raise ConfigError(f"invalid palette: {e}") from e
    if any(len(c) != 3 for c in out):
        raise ConfigError("palette colors must have 3 channels")
    return out


def config_from_dict(data: dict[str, Any]) -> Config:
    cfg = Config()
    known = {"ignore_index", "mask_suffix", "classes", "binary", "allow_empty_masks", "thresholds",
             "background_index", "analysis_max_side"}  # fmt: skip
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"unknown config keys: {', '.join(sorted(unknown))}")
    try:
        if "ignore_index" in data:
            cfg.ignore_index = int(data["ignore_index"])
        if "mask_suffix" in data:
            cfg.mask_suffix = str(data["mask_suffix"])
        if "binary" in data:
            cfg.binary = bool(data["binary"])
        if "background_index" in data:
            cfg.background_index = int(data["background_index"])
        if "analysis_max_side" in data:
            cfg.analysis_max_side = max(0, int(data["analysis_max_side"]))
        if "allow_empty_masks" in data:
            cfg.allow_empty_masks = bool(data["allow_empty_masks"])
    except (TypeError, ValueError) as e:
        raise ConfigError(f"invalid config value: {e}") from e
    if "classes" in data:
        cfg.classes = parse_classes(data["classes"])
    th = dict(data.get("thresholds", {}))
    per_class = th.pop("per_class", {})
    t_known = {f.name for f in fields(Thresholds)} - {"per_class"}
    bad = set(th) - t_known
    if bad:
        raise ConfigError(f"unknown thresholds: {', '.join(sorted(bad))}")
    for k, v in th.items():
        setattr(cfg.thresholds, k, type(getattr(cfg.thresholds, k))(v))
    try:
        cfg.thresholds.per_class = {int(k): dict(v) for k, v in per_class.items()}
    except (ValueError, TypeError) as e:
        raise ConfigError(f"invalid thresholds.per_class: {e}") from e
    return cfg


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"cannot read {path}: {e}") from e


def load_config(start: Path | None, explicit: Path | None = None) -> Config:
    """Load config from `explicit`, else seglint.toml / pyproject.toml in `start` or cwd."""
    if explicit is not None:
        data = _read_toml(explicit)
        return config_from_dict(data.get("tool", {}).get("seglint", data))
    dirs = [d for d in (start, Path.cwd()) if d is not None and d.is_dir()]
    for d in dirs:
        if (d / "seglint.toml").is_file():
            data = _read_toml(d / "seglint.toml")
            return config_from_dict(data.get("tool", {}).get("seglint", data))
        if (d / "pyproject.toml").is_file():
            section = _read_toml(d / "pyproject.toml").get("tool", {}).get("seglint")
            if section is not None:
                return config_from_dict(section)
    return Config()
