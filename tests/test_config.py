import pytest

from seglint.config import Config, ConfigError, load_config, parse_palette


def test_defaults(tmp_path):
    assert load_config(tmp_path) == Config()


def test_seglint_toml_and_pyproject(tmp_path):
    (tmp_path / "seglint.toml").write_text(
        'ignore_index = 0\nmask_suffix = "_m"\nclasses = { 0 = "bg", 1 = "fg" }\n'
        "[thresholds]\nnear_dup_hamming = 2\n"
        "[thresholds.per_class.1]\nmax_components_per_class = 3\n"
    )
    cfg = load_config(tmp_path)
    assert cfg.ignore_index == 0 and cfg.mask_suffix == "_m"
    assert cfg.classes == {0: "bg", 1: "fg"} and cfg.known_classes == {0, 1}
    assert cfg.thresholds.near_dup_hamming == 2
    assert cfg.thresholds.for_class(1, "max_components_per_class") == 3
    assert cfg.thresholds.for_class(2, "max_components_per_class") == 10

    other = tmp_path / "p"
    other.mkdir()
    (other / "pyproject.toml").write_text('[tool.seglint]\nbinary = true\nclasses = ["a", "b"]\n')
    cfg = load_config(other)
    assert cfg.binary and cfg.classes == {0: "a", 1: "b"}


def test_explicit_file_with_tool_table(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text("[tool.seglint]\nallow_empty_masks = true\n")
    assert load_config(None, f).allow_empty_masks


@pytest.mark.parametrize(
    "text",
    [
        "ignore_index = ",
        "bogus = 1\n",
        "[thresholds]\nnope = 1\n",
        'classes = { x = "a" }\n',
        'ignore_index = "abc"\n',
        "[thresholds.per_class]\nz = {a = 1}\n",
    ],
)
def test_invalid_config(tmp_path, text):
    (tmp_path / "seglint.toml").write_text(text)
    with pytest.raises(ConfigError):
        load_config(tmp_path)


def test_missing_explicit_file(tmp_path):
    with pytest.raises(ConfigError):
        load_config(None, tmp_path / "missing.toml")


def test_palette_forms_and_errors():
    assert parse_palette({"1": [255, 0, 0]}) == {(255, 0, 0): 1}
    assert parse_palette({"0,0,0": 0}) == {(0, 0, 0): 0}
    with pytest.raises(ConfigError):
        parse_palette([1])
    with pytest.raises(ConfigError):
        parse_palette({"1": [1, 2]})
    with pytest.raises(ConfigError):
        parse_palette({"x": [1, 2, 3]})


def test_tg_threshold_keys(tmp_path):
    (tmp_path / "seglint.toml").write_text(
        "background_index = 2\nanalysis_max_side = 0\n"
        "[thresholds]\njagged_mad_z = 7.5\nmin_split_samples = 12\n"
        "small_hole_max_area_frac = 0.001\n"
    )
    cfg = load_config(tmp_path)
    assert cfg.background_index == 2 and cfg.analysis_max_side == 0
    assert cfg.thresholds.jagged_mad_z == 7.5 and cfg.thresholds.min_split_samples == 12
    assert cfg.thresholds.small_hole_max_area_frac == 0.001
