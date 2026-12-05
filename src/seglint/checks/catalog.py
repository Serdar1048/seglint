"""Plain-language description of every check: the single source for the report's check table.

Each entry says what the check looks for, what a finding means, which settings change it
(`seglint.toml` keys, as `--explain-config` prints them) and its known weak spot. The weak spots
follow the "False-positive risk" lines of docs/checks.md; tests/test_report_ui.py checks that
every check id in docs/checks.md and in the registry has an entry here.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CheckInfo:
    name: str  # short plain name, e.g. "Fragmented mask"
    looks_for: str  # what the check looks for
    means: str  # what a finding means for the user
    settings: tuple[str, ...]  # config keys that change it (as in --explain-config)
    weakness: str  # known false-alarm risk / weak spot
    # "definite", "definite_warning" (T005/T006: only the WARNING level is definite),
    # "uncertain", "hygiene", "profile", "notice" or "experimental"
    kind: str


_T = "thresholds."

CHECK_INFO: dict[str, CheckInfo] = {
    # --- structure (S) ------------------------------------------------------------------------
    "S001": CheckInfo(
        "Image without a mask",
        "An image file with no mask of the same name.",
        "This image cannot be used for training or evaluation until it gets a mask.",
        ("mask_suffix",),
        "Images left unlabelled on purpose, or a mask naming scheme seglint does not know "
        "(set mask_suffix).",
        "definite",
    ),
    "S002": CheckInfo(
        "Mask without an image",
        "A mask file with no image of the same name.",
        "The mask is orphaned: its image is missing or named differently.",
        ("mask_suffix",),
        "Same naming caveat as S001; images stored outside the scanned folder.",
        "definite",
    ),
    "S003": CheckInfo(
        "Image and mask sizes differ",
        "Image and mask with different pixel sizes.",
        "The mask cannot line up with its image pixel for pixel.",
        (),
        "Datasets that store masks at a lower resolution on purpose are flagged on every sample.",
        "definite",
    ),
    "S004": CheckInfo(
        "Unreadable file",
        "An image or mask that cannot be decoded.",
        "The file is corrupt or in a format that cannot be read; the other checks skip it.",
        (),
        "Rare formats the image library does not support (some TIFF variants).",
        "definite",
    ),
    "S005": CheckInfo(
        "Unknown class value",
        "Mask pixels whose value is not in the declared class list (nor the ignore index).",
        "A label outside your class list: a typo in the labels, or an incomplete class list.",
        ("classes", "ignore_index"),
        "An incomplete classes list, or masks that store instance ids instead of classes. "
        "A single stray pixel is enough.",
        "definite",
    ),
    "S006": CheckInfo(
        "Unexpected mask format",
        "A mask that is not single-channel or palette-indexed (for example RGB).",
        "Class ids may not be read correctly from this mask.",
        (),
        "Colour-coded masks that are intended; pass the palette with --palette.",
        "definite",
    ),
    "S007": CheckInfo(
        "Photo rotation may not match the mask",
        "An image rotated by its EXIF tag (width and height swap) whose mask has the unrotated "
        "size.",
        "Depending on how your loader reads the image, the mask may be rotated against it.",
        (),
        "Pipelines that ignore EXIF for both image and mask are consistent, but still flagged.",
        "definite",
    ),
    "S008": CheckInfo(
        "Mask saved as JPEG",
        "A mask stored in a lossy format (JPEG).",
        "Compression changes pixel values near edges, so class ids are no longer exact.",
        (),
        "Very low: a JPEG mask is only harmless if its pixel values are never read as classes.",
        "definite",
    ),
    # --- statistics (T) -----------------------------------------------------------------------
    "T001": CheckInfo(
        "Empty mask",
        "A mask with no labelled object (only background or ignore pixels).",
        "The object was not annotated, or the mask was not saved.",
        ("allow_empty_masks", "background_index"),
        "Datasets with intentional negative (empty) samples; set allow_empty_masks = true.",
        "definite",
    ),
    "T002": CheckInfo(
        "Missing or very rare class in a split",
        "A class with no pixels, or very few pixels, in one split (or never seen at all).",
        "A model trained or tested on this split barely sees the class.",
        (_T + "rare_class_pixel_frac",),
        "Classes that are rare by nature, and small splits that miss a class by chance.",
        "uncertain",
    ),
    "T003": CheckInfo(
        "Unusual image size",
        "Images whose size or aspect ratio is far from the rest of the dataset.",
        "Information about the dataset, not about mask quality.",
        ("include_profile_checks", _T + "resolution_mad_z", _T + "resolution_min_rel_dev"),
        "Datasets that mix resolutions on purpose. Off by default (dataset profile).",
        "profile",
    ),
    "T004": CheckInfo(
        "Class mix differs between splits",
        "A split whose class proportions differ clearly from train.",
        "Evaluation on this split may not reflect training conditions.",
        (_T + "split_drift_z", _T + "split_drift_min_tv", _T + "min_split_samples"),
        "Splits that are small or stratified differently on purpose (for example a test set from "
        "another site).",
        "uncertain",
    ),
    "T005": CheckInfo(
        "Almost empty mask",
        "A mask whose object covers a tiny share of the image.",
        "Often a stray click or a truncated annotation instead of a real object.",
        (_T + "near_empty_info_frac", _T + "near_empty_warn_frac"),
        "Datasets of tiny objects (cells, stars, small defects). Only the WARNING level counts "
        "as a definite defect.",
        "definite_warning",
    ),
    "T006": CheckInfo(
        "Mask covers (almost) the whole image",
        "A mask whose object covers 95% or more of the image.",
        "Often an inverted mask (background labelled as object) or a filled placeholder.",
        (_T + "full_mask_info_frac", _T + "full_mask_warn_frac"),
        "Close-ups where the object really fills the frame; datasets where class 0 is not "
        "background. Only the WARNING level counts as a definite defect.",
        "definite_warning",
    ),
    # --- geometry (G) -------------------------------------------------------------------------
    "G001": CheckInfo(
        "Fragmented mask",
        "A class split into more separate parts than the limit (tiny specks not counted).",
        "The annotation may be broken into pieces, or several objects were merged into one class.",
        (_T + "max_components_per_class",),
        "Datasets with many small instances per class (cells, crowds); raise the limit per class.",
        "uncertain",
    ),
    "G002": CheckInfo(
        "Speckles",
        "Tiny isolated blobs of a class (a few pixels).",
        "Usually brush noise left by the annotation tool.",
        (_T + "speckle_max_area_frac", _T + "speckle_warn_count", _T + "relative_k_speckles"),
        "Tiny objects that are real; a class whose only object is tiny is still reported.",
        "uncertain",
    ),
    "G003": CheckInfo(
        "Small holes",
        "Small holes inside a class region.",
        "Usually gaps the annotator's brush missed.",
        (
            _T + "small_hole_max_area_frac",
            _T + "small_hole_warn_area_frac",
            _T + "relative_k_holes",
        ),
        "Objects with real holes (rings) and the pockets of very detailed outlines. The 0.2% "
        "WARNING floor was chosen on one dataset (ISIC) and is provisional.",
        "uncertain",
    ),
    "G004": CheckInfo(
        "Mask touches the image border",
        "An object cut by the image edge.",
        "Information about framing (the object may be cropped), not about mask quality.",
        ("include_profile_checks",),
        "High wherever objects are routinely cropped or fill the frame. Off by default (dataset "
        "profile).",
        "profile",
    ),
    "G005": CheckInfo(
        "Jagged outline (experimental)",
        "An outline much rougher than the rest of the dataset.",
        "Possibly a careless or noisy annotation.",
        ("experimental", _T + "jagged_mad_z"),
        "Measured at chance level in the benchmark; experimental and off by default.",
        "experimental",
    ),
    # --- relative to this dataset (R) ---------------------------------------------------------
    "R000": CheckInfo(
        "Relative checks skipped",
        "A dataset with too few usable samples to define what is normal.",
        "R001-R004 and the relative tiers of G002/G003 did not run. Not a defect.",
        (_T + "min_relative_samples",),
        "None; it is a notice.",
        "notice",
    ),
    "R001": CheckInfo(
        "Unusual object size for this dataset",
        "A class area (share of the image) far from what is normal in this dataset.",
        "The mask is much smaller or larger than the others: possibly truncated, a wrong class "
        "or a wrong crop.",
        (_T + "relative_k", _T + "relative_k_area_frac", _T + "relative_warn_factor"),
        "Datasets whose object sizes vary a lot; there it stays quiet on purpose.",
        "uncertain",
    ),
    "R002": CheckInfo(
        "Unusual object position for this dataset",
        "A class centre far from where this dataset normally puts it.",
        "The mask may be shifted or placed on the wrong spot.",
        (_T + "relative_k", _T + "relative_k_position", _T + "relative_warn_factor"),
        "Off-centre objects that are correct, and datasets whose composition varies by design. "
        "It cannot see the image, so it cannot tell which one it is.",
        "uncertain",
    ),
    "R003": CheckInfo(
        "Unusual shape for this dataset",
        "A largest part far more concave or stretched than the rest of the dataset.",
        "Possibly a bad polygon, or objects merged or cut.",
        (_T + "relative_k", _T + "relative_k_shape", _T + "relative_warn_factor"),
        "Datasets with legitimately varied shapes (vessels, roads, cracks).",
        "uncertain",
    ),
    "R004": CheckInfo(
        "Unusual number of objects for this dataset",
        "Many more separate parts of a class than usual in this dataset.",
        "Possibly a fragmented annotation or extra objects.",
        (_T + "relative_k", _T + "relative_k_object_count", _T + "relative_warn_factor"),
        "Datasets that mix single-object and multi-object images.",
        "uncertain",
    ),
    # --- dataset hygiene (L) ------------------------------------------------------------------
    "L001": CheckInfo(
        "Identical image file",
        "Image files that are byte-for-byte the same.",
        "The same picture is in the dataset twice; across splits it leaks test data into training.",
        (),
        "Datasets that repeat images on purpose (augmented copies saved to disk).",
        "hygiene",
    ),
    "L002": CheckInfo(
        "Near-duplicate image in the same split",
        "Images that look the same after resizing, re-encoding, brightness change, mirroring or "
        "rotation, inside one split.",
        "Repeated content; the model sees it more often than the rest.",
        (
            _T + "near_dup_hamming",
            _T + "near_dup_dhash_hamming",
            _T + "near_identical_hamming",
            _T + "near_identical_dhash_hamming",
        ),
        "Augmented copies saved on purpose, and photos that are similar by nature. Cropped copies "
        "are mostly missed.",
        "hygiene",
    ),
    "L003": CheckInfo(
        "Near-duplicate image across splits (leakage)",
        "The same image (or a lightly changed copy) in two different splits.",
        "Test or validation data leaks into training, so evaluation scores look better than they "
        "are.",
        (
            _T + "near_dup_hamming",
            _T + "near_dup_dhash_hamming",
            _T + "near_identical_hamming",
            _T + "near_identical_dhash_hamming",
        ),
        "Photos that are similar by nature can match at the 'similar' level. Cropped copies are "
        "mostly missed.",
        "hygiene",
    ),
    "L004": CheckInfo(
        "Duplicate images with different masks",
        "A duplicate pair whose two masks disagree (low overlap, IoU).",
        "The same picture was annotated twice in different ways; at least one mask may be wrong.",
        (_T + "mask_iou_warn", _T + "mask_iou_info"),
        "Two annotators drawing the same object slightly differently; the IoU limits are "
        "provisional.",
        "uncertain",
    ),
}

KIND_LABELS = {
    "definite": "definite defect",
    "definite_warning": "definite at WARNING, to review at INFO",
    "uncertain": "to review",
    "hygiene": "dataset hygiene",
    "profile": "dataset profile",
    "notice": "notice",
    "experimental": "experimental",
}


def check_info(check_id: str) -> CheckInfo | None:
    return CHECK_INFO.get(check_id)


def check_name(check_id: str) -> str:
    info = CHECK_INFO.get(check_id)
    return info.name if info else check_id
