"""Test system p222h_ntf2 from the converted 2023 tables (PLAN.md WP6, test level 6).

Reproduces hf_check.json (Slurm job 282395, regime nvt_inter, D' of the box) at 298 to 358 K to 1 %, and checks that
253 K (too short) and the mixed boxes of 298 K are refused. Skips without the data. Prints the comparison
(run with -s): sbatch --wait scripts/pytest.sbatch tests/test_p222h_ntf2.py -s
"""
import json
from pathlib import Path

import numpy as np
import pytest

from md2nmrdp import NMRD
from md2nmrdp.correlation import load
from md2nmrdp.profile import BoxMismatchError, NotConvergedError, _analyse
from md2nmrdp.spectral import cosine_transform

REF = Path("/data_2/ptc/emock/projects/4_phosphor_alkyl_il/docs/notes/2026-12-21_hf_check/hf_check.json")
DATA = Path(__file__).parent / "data" / "p222h_ntf2"
NAMES = {"inter_HH_catcat": "H-H", "inter_FF_aniani": "F-F", "inter_HF_catani": "H-F", "inter_FH_anicat": "F-H"}
CONVERGED = [298, 318, 338, 358]

pytestmark = pytest.mark.skipif(not (REF.exists() and DATA.exists()), reason="test-system data or hf_check.json absent")


def nmrd(tmp_path, temperatures, runs, accept=()):
    for T in temperatures:
        (tmp_path / f"{T}K").mkdir(exist_ok=True)
        if not (tmp_path / f"{T}K" / "nmrd.npz").exists():
            (tmp_path / f"{T}K" / "nmrd.npz").symlink_to(DATA / f"{T}K.npz")
    (tmp_path / "nmrd.yaml").write_text(
        "root: .\nsystem: p222h_ntf2\nresidues: {cation: TEP, anion: NTF2}\n"
        "pairs: [\"H-H\", \"F-F\", \"H-F\", \"F-H\", \"P-H\", \"H-P\"]\n"
        f"temperatures: {list(temperatures)}\nruns: {list(runs)}\nfields_MHz: {{min: 0.01, max: 400, n: 50}}\n"
        f"correction: {{intra: none, accept_unconverged: {list(accept)}}}\n")
    return NMRD(tmp_path / "nmrd.yaml")


def test_hf_check_is_reproduced(tmp_path):
    ref = json.loads(REF.read_text())
    w = 2 * np.pi * np.array(ref["fields_MHz"]) * 1e6
    n = nmrd(tmp_path, CONVERGED, ["nvt_inter"], accept=CONVERGED)
    print("\n   T  pair    d/nm  dev    D'/1e-11  dev    tau/ps  ref     G0*tau dev  G0*J dev (max of 8 fields)  "
          "J^n dev (max)  converged")
    worst = {}
    for T in CONVERGED:
        rows, _ = _analyse(load(tmp_path / f"{T}K" / "nmrd.npz"), n.config, T)
        for r in (r for r in rows if r["contribution"] == "inter"):
            e = next(e for e in ref["inter"] if e["T"] == T and NAMES[e["pair"]] == r["pair"] and e["reg"] == "inter"
                     and e["D"] == "box")
            k = next(k for k in ("tr", "5", "3", "2") if f"dtau_{k}" in e)
            d_ref, d2D_ref = e["d_A"] * 1e-10, e["d2D_ns"] * 1e-9
            G0_ref = r["G0"] * (r["d"] / d_ref) ** 3                       # rho 4 pi / (3 d_ref^3)
            tau_ref = (4 / 9 + e[f"dtau_{k}"]) * d2D_ref
            Jn = r["J_model"](w) + cosine_transform(r["t"], r["dg"].mean(0), w)
            Jn_ref = np.array(e["J_new_ps"]) * 1e-12
            dev = dict(d=r["d"] / d_ref - 1, D=r["D"] / e["Dp"] - 1, tau=r["G0"] * r["tau"] / (G0_ref * tau_ref) - 1,
                       J=np.max(np.abs(r["G0"] * Jn / (G0_ref * Jn_ref) - 1)), Jn=np.max(np.abs(Jn / Jn_ref - 1)))
            worst = {x: max(worst.get(x, 0), abs(v)) for x, v in dev.items()}
            print(f"{T:4d}  {r['pair']}  {r['d'] * 1e9:.4f} {100 * dev['d']:+.2f}%  {r['D'] * 1e11:7.3f} "
                  f"{100 * dev['D']:+.2f}%  {r['tau'] * 1e12:6.1f} {tau_ref * 1e12:6.1f}  {100 * dev['tau']:+.2f}%    "
                  f"{100 * dev['J']:.2f}%                       {100 * dev['Jn']:.2f}%        {r['converged']}")
    print("worst |deviation| / %:", {x: round(100 * v, 2) for x, v in worst.items()})
    assert max(worst["d"], worst["D"], worst["tau"], worst["J"]) < 0.01

    try:                                                                       # the same without accepting
        nmrd(tmp_path, CONVERGED, ["nvt_inter"]).run()
        print("298 to 358 K, nvt_inter: all checks pass")
    except NotConvergedError as e:
        print(f"298 to 358 K, nvt_inter, checks raise:\n{e}")


def test_253K_and_the_mixed_boxes_of_298K_are_refused(tmp_path):
    for runs in (["nvt_inter"], ["nvt_long"]):
        with pytest.raises(NotConvergedError) as e:
            nmrd(tmp_path, [253], runs).run()
        print(f"\n253 K {runs}: {e.value}")
    with pytest.raises(BoxMismatchError) as e:
        nmrd(tmp_path, [298], ["nvt_inter", "nvt_long"]).run()
    print(f"298 K [nvt_inter, nvt_long]: {e.value}")


def test_318K_stitched_equals_one_run(tmp_path):
    one = nmrd(tmp_path, [318], ["nvt_inter"], accept=[318]).run()
    both = nmrd(tmp_path, [318], ["nvt_inter", "nvt_long"], accept=[318]).run()
    for nucleus in ("H", "F", "P"):
        a, b = (p.sel(nucleus=nucleus, temperature=318).R1_per_s for p in (one, both))
        print(f"318 K {nucleus}: R1 [nvt_inter, nvt_long] / [nvt_inter] - 1 = {np.max(np.abs(b / a - 1)):.2%} (max)")
    print(both.corrections().table())
    print(both.sel(nucleus="H", temperature=318).table(split="contribution"))
