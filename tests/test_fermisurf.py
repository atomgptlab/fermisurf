"""Regression tests on small JARVIS-DFT calculations (Na and Al).

Reference values are the FermisurfDB entries for the same calculations.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from fermisurf import core as fc
from fermisurf.analysis import _formula, analyze
from fermisurf.cli import main as cli

DATA = Path(__file__).parent / "data"
NA = DATA / "Na_vasprun.xml.gz"
AL = DATA / "Al_vasprun.xml.gz"


def test_read_vasprun_gz():
    cell, kpts, eig, ef, info = fc.read_vasprun(NA)
    assert cell.symbols == ["Na"]
    assert info["nelect"] == 7
    assert kpts.shape[1] == 3 and len(eig) >= 1
    assert eig[0].shape[1] == len(kpts)
    assert ef == pytest.approx(0.3772, abs=1e-3)


def test_formula():
    assert _formula(["Mg", "B", "B"]) == "MgB2"
    assert _formula(["Al", "Al"]) == "Al"


def test_na_free_electron_sphere():
    m = analyze(NA, plots=False, dhva_orbits=False)
    assert len(m["bands"]) == 1
    b = m["bands"][0]
    assert b["type"] == "electron"
    occ = b["topology"]["occupied"]["components"]
    assert len(occ) == 1  # one closed pocket centered at Gamma
    assert occ[0]["wrap_rank"] == 0 and occ[0]["centre"] == "G"
    t = m["totals"]
    assert t["dos_EF_states_eV_atom"] == pytest.approx(0.46967, rel=1e-3)
    assert t["plasma_eV"] == pytest.approx(6.0277, rel=1e-3)
    assert t["electron_count_from_bands"] == pytest.approx(7.0, abs=0.01)


def test_al_sheets_and_dhva(tmp_path):
    m = analyze(AL, out_dir=tmp_path, label="Al", plots=False)
    assert [(b["band"], b["type"]) for b in m["bands"]] == [
        (2, "hole"),
        (3, "electron"),
    ]
    assert m["totals"]["dos_EF_states_eV_atom"] == pytest.approx(
        0.41767, rel=1e-3
    )
    f2 = max(o["F_T"] for o in m["bands"][0]["dhva"]["[100]"])
    assert f2 == pytest.approx(64607, rel=0.01)
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert saved["formula"] == "Al"
    assert saved["code_version"].startswith("fermisurf ")


def test_wigner_seitz_clipping_inside_zone():
    cell, kpts, eig, ef, _ = fc.read_vasprun(NA)
    lo, eig = fc.trim_bands(eig, ef, 1.5)
    grids, _ = fc.interpolate(cell, kpts, eig[:1], 3)
    rec = cell.reciprocal
    ws = fc.WignerSeitz(rec)
    band = next(g for g in grids[0] if g.min() < ef < g.max())
    tri, _ = fc.ws_isosurface(band, ef, rec, ws)
    assert len(tri)
    assert ws.contains(tri.reshape(-1, 3), 1e-6).all()
    # a free-electron sphere: nearly constant |k|
    r = np.linalg.norm(tri.reshape(-1, 3), axis=1)
    assert r.std() / r.mean() < 0.02


def test_cli(tmp_path, capsys):
    assert cli(["--version"]) == 0
    assert "fermisurf" in capsys.readouterr().out
    rc = cli(["analyze", str(NA), "-o", str(tmp_path), "--no-plots", "-q"])
    assert rc == 0
    assert (tmp_path / "metrics.json").is_file()
