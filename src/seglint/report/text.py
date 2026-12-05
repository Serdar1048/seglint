"""Every user-facing sentence of the HTML report, in one place (English).

The template only arranges these strings; a translation would replace this dict. Strings with
`{name}` fields are filled with `str.format` in the template or in report/html.py.
Check names and descriptions live in seglint.checks.catalog (one source for all checks).
"""

from __future__ import annotations

TEXT: dict[str, str] = {
    # header and overview card
    "title": "seglint report",
    "overview_headline": "{flagged} of {n} samples have at least one suspicious finding ({pct})",
    "overview_none": "No suspicious findings in {n} samples",
    "overview_clean": "clean",
    "overview_error": "ERROR",
    "overview_warning": "WARNING",
    "overview_info": "INFO",
    "overview_bar_label": "Samples by their highest severity",
    "overview_bar_help": "Each sample is counted once, under the highest severity of its findings.",
    "overview_dataset_level": "plus {n} dataset-level finding(s) that concern a split or the "
    "whole dataset, not one sample.",
    "overview_findings": "{n} suspicious findings in total",
    "meta_samples": "{n} samples",
    "meta_splits": "splits: {splits}",
    "meta_no_splits": "no splits",
    "meta_sensitivity": "sensitivity: {preset} (k = {k})",
    "meta_k": "k = {k}",
    "meta_budget": "budget: {budget}",
    "meta_no_budget": "budget: not set",
    "meta_scanned": "scanned in {s} s",
    "timing_title": "Timing",
    "timing_help": "Wall-clock seconds on the machine that wrote this report. They depend on "
    "the machine, the disk and other programs, and do not change any finding.",
    "timing_rows": (
        ("discovery_s", "finding the files"),
        ("pass1_s", "pass 1: reading each mask (per-sample checks)"),
        ("pass2_s", "pass 2: dataset checks"),
        ("total_s", "total scan (also statistics and ranking)"),
    ),
    "timing_workers": "workers",
    "timing_samples": "samples",
    "suspicious_note": "Findings are suspicious samples to look at, not confirmed errors. "
    'Relative findings mean "extreme relative to this dataset", not "error".',
    "severity_help": "ERROR = structure or leakage problem; WARNING = likely defect; "
    "INFO = worth a look.",
    # tabs
    "tabs_label": "Report sections",
    "tab_overview": "Overview",
    "tab_review": "Review list",
    "tab_duplicates": "Duplicates & leakage",
    "tab_normal": "This dataset's normal",
    "tab_checks": "Checks reference",
    "tab_reproduce": "Reproduce",
    "sev_tab_title": "{sev} findings ({n})",
    "sev_tab_help": "Grouped by check, most suspicious first.",
    "images_note": "Images are shown for the highest-scoring examples of each check ({n} of {m}).",
    "group_count": "{n} finding{s}, {m} with images",
    "group_table": "Show all {n} findings as a table",
    "filters_title": "Filters",
    "group_images": "Images: showing the {shown} highest-scoring of {total} suspicious findings "
    "of this check (all severities).",
    "group_pair_images": "Images of these pairs are in the Duplicates & leakage tab.",
    "tab_empty_error": "No ERROR findings. Structural checks that ran: {ids}.",
    "tab_empty": "No {sev} findings. Checks that ran: {ids}.",
    "tab_empty_none": "No {sev} findings.",
    "review_none": "No review list: run with --budget N (the N most suspicious samples) or "
    "--review-checks.",
    "dup_empty": "No duplicate images found.",
    "normal_empty": "Not available in this report (the relative statistics were not computed).",
    "note_title": "Note",
    "go_tab": "Open the {tab} tab",
    # where to start
    "start_title": "Where to start",
    "start_leak": "{n} duplicate pair(s) or identical file(s) across splits ({tiers}): the same "
    "image is in more than one split, so evaluation scores can be too optimistic. Fix these "
    "first.",
    "start_definite": "Definite defects in {n} sample(s): {kinds}. These are not a matter of "
    "judgement; look at them first.",
    "start_uncertain": "{n} sample(s) to review: their masks exceed a heuristic limit or are "
    "extreme relative to this dataset. The findings list below is ordered by severity and "
    "suspicion; start at the top.",
    "start_uncertain_budget": "{n} sample(s) to review: their masks exceed a heuristic limit or "
    "are extreme relative to this dataset. The review list holds the {budget} most suspicious "
    "ones.",
    "start_hygiene": "{n} duplicate pair(s) or identical file(s) inside a split ({tiers}). They "
    "do not leak between splits, but repeated images weigh more in training; check that they "
    "are intended.",
    "tier_near_identical": "{n} near-identical ({sev})",
    "tier_similar": "{n} similar ({sev})",
    "tier_identical_files": "{n} byte-identical file(s) ({sev})",
    "group_definite_clean": "No structural problems found ({ids} clean).",
    "group_definite_clean_none": "No structural problems found.",
    "start_clean": "No suspicious findings. That does not prove the masks are right: errors "
    "visible only against the image are out of scope (see the note at the bottom).",
    "go_there": "Go there",
    "warning_prefix": "Warning:",
    "start_majority_title": "Read this first: the 'normal' of this dataset may be unusual",
    "group_definite": "Definite defects",
    "group_definite_help": "Objective problems (file, structure, empty or image-filling masks). "
    "Never cut by --budget.",
    # short caveats shown next to a check in the "Definite defects" box (severity unchanged)
    "definite_notes": {"T006": "(an object can legitimately fill the image)"},
    "group_uncertain": "To review (heuristic or extreme for this dataset)",
    "group_uncertain_help": "A fixed but heuristic limit was crossed, or the mask is extreme "
    "relative to the rest of this dataset. Often a defect, sometimes a correct but unusual mask.",
    "group_samples": "{n} sample(s)",
    "group_empty": "none",
    # check table
    "checks_title": "Checks at a glance",
    "checks_help": "One row per check. Click a row (or its ?) for what the check looks for, "
    "what a finding means, the setting that changes it and its known weak spot.",
    "col_check": "check",
    "col_name": "what it is",
    "col_kind": "type",
    "col_samples": "flagged samples",
    "samples_findings": "{samples} samples ({findings} findings)",
    "pairs_samples": "{pairs} pair(s) ({samples} samples)",
    "col_severity": "severity",
    "col_threshold": "threshold · where it comes from",
    "col_examples": "examples shown",
    "no_findings_row": "no suspicious findings",
    "detail_looks_for": "Looks for",
    "detail_means": "What a finding means",
    "detail_settings": "Change it with",
    "detail_no_settings": "no threshold (any occurrence counts)",
    "detail_weakness": "Known weak spot",
    "detail_toml": "in seglint.toml: {keys}",
    "per_class_note": " (per-class overrides set)",
    "source_default": "default",
    "source_calibrated": "calibrate",
    "source_user": "your config",
    "source_cli": "command line",
    "k_fallback": "{v} (uses relative_k = {k})",
    # findings list
    "findings_count": "{shown} of {total} findings match",
    "findings_more": "Show {n} more",
    "findings_col_sev": "severity",
    "findings_col_check": "check",
    "findings_col_sample": "sample",
    "findings_col_split": "split",
    "findings_col_class": "class",
    "findings_col_why": "why it was flagged",
    "findings_col_view": "example",
    "findings_view": "view",
    "findings_noscript": "The full findings list needs JavaScript; the example cards below "
    "work without it.",
    "filter_check": "check",
    "filter_sev": "severity",
    "filter_split": "split",
    "filter_class": "class",
    "filter_search": "search",
    "filter_all": "all",
    "filter_placeholder": "file name or message",
    "filter_strength": "Show only the strongest findings",
    "filter_strength_help": "Slide right to keep only relative findings that are further past "
    "their threshold. It can only narrow the list: findings below the threshold are not in this "
    "page.",
    "filter_strength_title": "Hides relative findings whose distance from the normal is below t "
    "times the threshold; it can only tighten, because findings under the current threshold are "
    "not in this page.",
    # mask panel captions
    "mask_binary": "white = {label}",
    "mask_binary_ignore": ", light gray = ignore ({v})",
    "mask_class": "class {cls}",
    "mask_ignore": "ignore ({v})",
    "mask_multi": "",
    "mask_empty": "background only",
    # normal panel
    "normal_title": "What is normal in this dataset",
    "normal_badge": "Information, not a warning",
    "normal_help": "The relative checks compare every mask with these values. Median: the "
    "middle value. Normal range: median plus or minus k typical deviations (MAD: median absolute "
    "deviation, a typical-deviation measure that one odd mask cannot distort).",
    "col_meaning": "what it means",
    # duplicates
    "dup_title": "Duplicates and leakage",
    "dup_leak": "Leakage: {n} pair(s) across splits. A copy of a training image in validation or "
    "test makes evaluation scores look better than they are.",
    "dup_none_across": "No duplicate pair across splits.",
    "dup_tiers": "near-identical: the two images differ only by resizing, re-encoding or a small "
    "brightness change. similar: they match more loosely and may be different photos of the same "
    "scene.",
    "dup_l001": "{n} sample(s) have a byte-identical copy (L001); see the L001 examples above.",
    # footer
    "footer_title": "Reproduce and adjust",
    "footer_command": "Command",
    "footer_adjust": "To change a threshold, put its key in seglint.toml (for example "
    "[thresholds] small_hole_warn_area_frac = 0.004) and run the command again. "
    "seglint check --explain-config prints every value and where it comes from; "
    "seglint calibrate proposes values for your data.",
    "footer_limits": "seglint judges masks without looking at the image content. It cannot "
    "catch errors that are visible only against the image: a shifted or slightly too large mask, "
    "a coarse polygon, or the mask of another image. A clean report is not proof of correct "
    "masks.",
    "clean_checks": "Checks that ran and found nothing: ",
}

# One sentence per measure of the "What is normal" panel.
MEASURE_MEANING: dict[str, str] = {
    "area_frac": "How much of the image the class covers.",
    "centroid_x": "Where the class sits from left (0) to right (1).",
    "centroid_y": "Where the class sits from top (0) to bottom (1).",
    "solidity": "How filled-in the largest part is (1 = no dents; low = C-shaped or concave).",
    "elongation": "How stretched the largest part is (1 = round or square).",
    "object_count": "How many separate parts the class has.",
    "hole_share": "Share of the class area taken by small holes.",
    "speck_count": "How many tiny blobs the class has.",
}

SOURCE_LABELS = {
    "default": TEXT["source_default"],
    "calibrated": TEXT["source_calibrated"],
    "user config": TEXT["source_user"],
    "cli": TEXT["source_cli"],
}


def source_label(source: str) -> str:
    """Plain label of a config source ("cli (--sensitivity strict)" -> "command line ...")."""
    for raw, label in SOURCE_LABELS.items():
        if source == raw:
            return label
        if source.startswith(raw + " "):
            return label + source[len(raw) :]
    return source
