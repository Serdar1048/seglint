# Check catalog

Every check reports something *suspicious*, never a verdict: datasets may use unusual but
intentional conventions. `score` (0..1) ranks issues in reports. Structural checks describe
file-level facts, so their score is always 1.0.

Accuracy numbers below come from `tests/test_structural.py` on the synthetic set built by
`tests/fixtures/make_dataset.py` (seed 0): 62 clean samples and 24 injected ones, 86 in total.
Per check: recall 100% and 0 false alarms (no S issue on clean samples, no other check id on
injected ones). These are results on synthetic data; real datasets can behave differently.

## Structural (S), scope: sample

None of the S checks has a numeric threshold; all are exact comparisons, so nothing was tuned.

### S001 - image without a mask (ERROR)
- Catches: an image file with no mask matched by stem (case-insensitive, any extension,
  optional `mask_suffix` / `_mask` / `_segmentation` / `_gt`).
- Threshold: none.
- False-positive risk: unlabeled negative images that are intentionally left without a mask,
  or a mask naming scheme not covered by the suffix list (set `mask_suffix`).
- Measured: recall 3/3, 0 false alarms.

### S002 - orphan mask (ERROR)
- Catches: a mask file with no matching image.
- Threshold: none.
- False-positive risk: same naming-scheme caveat as S001; images stored outside the scanned
  `images` directory.
- Measured: recall 3/3, 0 false alarms.

### S003 - image/mask size mismatch (ERROR)
- Catches: image and mask pixel sizes differ (image read in raw orientation, no EXIF transpose).
  When the mask equals the image with width and height swapped, the message and
  `data.transposed` say so.
- Threshold: none (exact equality).
- False-positive risk: low. Datasets that deliberately store masks at lower resolution would
  be flagged on every sample.
- Measured: recall 3/3, 0 false alarms.

### S004 - unreadable or corrupt file (ERROR)
- Catches: an image or mask that Pillow cannot decode. Emitted by the pipeline itself
  (`pipeline.run_pass1`), not by `checks/structural.py`; the pipeline then skips the checks that
  need both files for that sample. Not emitted when S004 is excluded via `--select/--ignore`.
- Threshold: none.
- False-positive risk: very low; formats Pillow does not support (e.g. some TIFF variants) are
  reported as unreadable.
- Measured: recall 4/4 (2 images, 2 masks), 0 false alarms.

### S005 - class value outside the declared list (ERROR)
- Catches: mask pixels whose value is neither in `classes` nor `ignore_index`. `data.values`
  lists up to 20 offending values, `data.fraction` the share of pixels.
- Threshold: none; any single pixel counts. Only runs when a class list is configured. Skipped
  for multichannel masks (see S006) and for JPEG masks, where compression noise creates bogus
  values (S008 reports those).
- False-positive risk: an incomplete `classes` list; masks that encode instances rather than
  classes; masks whose ignore label is not `ignore_index`. A lone stray pixel is flagged too.
- Measured: recall 3/3, 0 false alarms.

### S006 - unexpected mask mode (WARNING)
- Catches: masks that are not single-channel or indexed (accepted PIL modes: `P`, `L`, `1`, `I`,
  `I;16*`), e.g. RGB/RGBA or two-channel masks. RGB/RGBA is accepted when a palette is configured.
- Threshold: none.
- False-positive risk: color-coded masks that are intentional but the palette was not passed
  (use `--palette`).
- Measured: recall 2/2, 0 false alarms.

### S007 - EXIF orientation vs. mask size (WARNING)
- Catches: an image with EXIF orientation 5-8 (width and height swap when displayed) whose mask
  has exactly the raw image size, so the mask may be misaligned with the displayed image.
- Threshold: none. Square images are skipped (size never changes). If the mask instead matches
  the swapped size, S003 reports it and S007 stays quiet.
- False-positive risk: pipelines that ignore EXIF consistently for image and mask are
  self-consistent and fine, but would still be flagged. Orientations 2-4 never change size and
  are not flagged.
- Measured: recall 3/3, 0 false alarms; clean controls with orientation 3 and a square
  orientation-6 image were not flagged.

### S008 - lossy mask format (WARNING)
- Catches: mask files whose actual format (from the header, not the extension) is JPEG/MPO,
  since compression alters class ids.
- Threshold: none.
- False-positive risk: very low; a JPEG mask can still be harmless if it was never classified by
  pixel value, but that is rare.
- Measured: recall 3/3, 0 false alarms.
