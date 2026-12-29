"""Config loading and run discovery (PLAN.md section 2, WP5)."""
import pytest

from md2nmrdp.io import load_config, run_directories

CONFIG = """\
root:         data
system:       my_liquid
residues:     {cation: TEP, anion: NTF2}
pairs:        ["H-H", "H-F"]
temperatures: [298, 318]
runs:         [nvt]
fields_MHz:   {min: 0.01, max: 400, n: 200}
correction:
  inter:      hwang-freed
  master_curve: [298, 318]
"""


def config(tmp_path, text=CONFIG, **replace):
    for old, new in replace.items():
        text = text.replace(old, new)
    (tmp_path / "nmrd.yaml").write_text(text)
    return tmp_path / "nmrd.yaml"


def test_config_loads_with_defaults_and_absolute_root(tmp_path):
    c = load_config(config(tmp_path))
    assert c["root"] == (tmp_path / "data").resolve()
    assert c["correction"]["intra"] == "kww" and c["correction"]["diffusion"] == "msd"
    assert c["fields_MHz"] == {"min": 0.01, "max": 400, "n": 200}
    assert c["groups"] is None and c["pairs"] == ["H-H", "H-F"]
    assert c["estimates"] == {"D_inter_m2_s": {}}
    e = load_config(config(tmp_path, **{"runs:": "estimates: {d_nm: 0.3, D_inter_m2_s: {298: 2e-11}}\nruns:"}))
    assert e["estimates"] == {"d_nm": 0.3, "D_inter_m2_s": {298.0: 2e-11}}


@pytest.mark.parametrize("old, new, message", [
    ("system:", "sytem:", "missing system"),
    ("runs:", "colour: red\nruns:", "unknown key colour; valid: root, system"),
    ('"H-F"', '"H-X"', "nuclei: H, F, P"),
    ("hwang-freed", "hwang", "is not one of hwang-freed, none"),
    ("master_curve: [298, 318]", "master_curve: [253, 318]", r"\[253\] not in temperatures"),
    ("master_curve: [298, 318]", "master_curve: [318]", "two or more converged temperatures"),
    ("master_curve: [298, 318]", "master_curve: []", "two or more converged temperatures"),
    ("inter:      hwang-freed", "diffusion: yeh-hummer", "needs correction.viscosity_mPas"),
    ("n: 200", "n: 200, step: 1", "unknown key step"),
    ("runs:", "estimates: {d: 0.3}\nruns:", "unknown key d; valid: d_nm"),
    ("runs:", "estimates: {D_inter_m2_s: {253: 2e-11}}\nruns:", r"\[253.0\] not in temperatures"),
    ("runs:", "estimates: {d_nm: -0.3}\nruns:", "must be positive"),
    ("runs:", "estimates: {D_inter_m2_s: 2e-11}\nruns:", "give d_nm"),
])
def test_config_refuses_wrong_keys_and_strings(tmp_path, old, new, message):
    with pytest.raises(ValueError, match=message):
        load_config(config(tmp_path, **{old: new}))


def test_run_directories_are_found_or_refused(tmp_path):
    c = load_config(config(tmp_path))
    (tmp_path / "data" / "298K" / "nvt").mkdir(parents=True)
    assert run_directories(c, 298) == {"nvt": (tmp_path / "data" / "298K" / "nvt").resolve()}
    with pytest.raises(FileNotFoundError, match="318 K: no run folder"):
        run_directories(c, 318)
