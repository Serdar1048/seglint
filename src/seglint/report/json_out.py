"""JSON report (schema_version 1)."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from seglint import __version__
from seglint.config import Config, effective_values
from seglint.models import Severity
from seglint.pipeline import PipelineResult

SCHEMA_VERSION = 1


def class_stats(result: PipelineResult) -> dict[str, Any]:
    """Pixel counts per class, overall and per split."""
    total: Counter[int] = Counter()
    by_split: dict[str, Counter[int]] = {}
    for r in result.records:
        total.update(r.class_pixel_counts)
        by_split.setdefault(r.split or "", Counter()).update(r.class_pixel_counts)
    return {
        "pixels": {str(k): v for k, v in sorted(total.items())},
        "pixels_by_split": {
            s: {str(k): v for k, v in sorted(c.items())} for s, c in sorted(by_split.items())
        },
    }


def build_report(
    result: PipelineResult, cfg: Config, dataset_path: str, layout: str, fail_on: Severity
) -> dict[str, Any]:
    by_check = Counter(i.check_id for i in result.issues)
    by_sev = Counter(i.severity.name for i in result.issues)
    splits = Counter(s.split or "" for s in result.samples)
    return {
        "schema_version": SCHEMA_VERSION,
        "seglint_version": __version__,
        "summary": {
            "dataset": dataset_path,
            "layout": layout,
            "n_samples": len(result.samples),
            "n_records": len(result.records),
            "n_issues": len(result.issues),
            "by_severity": {s.name: by_sev.get(s.name, 0) for s in Severity},
            "by_check": dict(sorted(by_check.items())),
            "fail_on": fail_on.name,
        },
        "config": {
            **{
                k: v
                for k, v in asdict(cfg).items()
                if k not in ("palette", "classes", "reference", "sources")
            },
            # where every effective value comes from: cli | user config | calibrated | default
            "provenance": {key: src for key, _, src in effective_values(cfg)},
            "reference": {"n_samples": cfg.reference.n_samples} if cfg.reference else None,
            "classes": {str(k): v for k, v in cfg.classes.items()},
            "palette": {",".join(map(str, k)): v for k, v in cfg.palette.items()},
        },
        "issues": [
            {
                "check_id": i.check_id,
                "severity": i.severity.name,
                "sample_id": i.sample_id,
                "split": i.split,
                "message": i.message,
                "score": i.score,
                "data": i.data,
            }
            for i in result.issues
        ],
        "class_stats": class_stats(result),
        "splits": dict(sorted(splits.items())),
    }


def write_json(report: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
