"""Fermi surface from a VASP calculation (no IFermi / pymatgen).

Reads the band energies from a vasprun.xml (any SCF or static run; the
irreducible k-points are fine), Fourier-interpolates them with BoltzTraP2,
extracts each band's Fermi sheet inside the Wigner-Seitz Brillouin zone and
writes an interactive 3D plot with the high-symmetry points labelled.

    python -m fermisurf.vasp_fermi --vasprun vasprun.xml --out fs.html
    python -m fermisurf.vasp_fermi --vasprun vasprun.xml --mu 0.1 \
        --interpolation-factor 8

For per-band images and quantitative metrics (DOS, v_F, plasma energy,
topology, dHvA orbits) see fermisurf.analysis (``fermisurf analyze``).
"""

from __future__ import annotations

import argparse

import numpy as np

from fermisurf import core as fc


def build_surface(
    vasprun="vasprun.xml",
    interpolation_factor=5,
    mu=0.0,
    wigner_seitz=True,
    window=1.0,
):
    """Fermi surface of every band crossing E_F + mu.

    Returns a dict with ``cell``, ``rec`` (reciprocal rows, 2pi incl.),
    ``ws`` (WignerSeitz), ``efermi``, ``labels`` [(name, cart)] and
    ``sheets`` [(name, triangles (F, 3, 3) in Cartesian 1/Angstrom)].
    """
    cell, kpts, eig, ef, _ = fc.read_vasprun(vasprun)
    if len(eig) == 2 and np.abs(eig[0] - eig[1]).max() < 0.01:
        eig = eig[:1]  # ISPIN=2 run of a non-magnetic metal
    lo, eig = fc.trim_bands(eig, ef + mu, window)
    grids, _ = fc.interpolate(cell, kpts, eig, interpolation_factor)
    rec = cell.reciprocal
    ws = fc.WignerSeitz(rec)
    level = ef + mu
    sheets = []
    for s, g in enumerate(grids):
        spin = "" if len(grids) == 1 else (" up", " down")[s]
        for i, band in enumerate(g):
            if not band.min() < level < band.max():
                continue
            if wigner_seitz:
                t, _ = fc.ws_isosurface(band, level, rec, ws)
            else:
                surf = fc.isosurface(band, level, rec)
                t = surf.verts[surf.faces]
            if len(t):
                sheets.append((f"band {lo + i + 1}{spin}", t))
    _, canon = fc.high_symmetry_points(cell)
    labels = [(k, c) for k, c in canon if ws.contains(c[None], 1e-4)[0]]
    return dict(
        cell=cell, rec=rec, ws=ws, efermi=ef, labels=labels, sheets=sheets
    )


def write_html(fs, out=None, title=""):
    """Plotly figure of build_surface() output; written to ``out`` if
    given. Returns the figure."""
    colors = fc.BAND_COLORS
    sheets = [
        (t, name, colors[i % len(colors)])
        for i, (name, t) in enumerate(fs["sheets"])
    ]
    return fc.plot_html(out, sheets, fs["ws"], fs["labels"], title)


def main(argv=None):
    ap = argparse.ArgumentParser(description="VASP Fermi surface")
    ap.add_argument("--vasprun", default="vasprun.xml")
    ap.add_argument(
        "--interpolation-factor",
        type=float,
        default=5,
        help="Fourier interpolation density factor",
    )
    ap.add_argument(
        "--mu",
        type=float,
        default=0.0,
        help="energy offset from E_F in eV (isosurface at E_F + mu)",
    )
    ap.add_argument(
        "--no-wigner-seitz",
        action="store_true",
        help="use the reciprocal cell instead of the Wigner-Seitz BZ",
    )
    ap.add_argument("--out", default="fermi_surface.html")
    args = ap.parse_args(argv)

    fs = build_surface(
        args.vasprun,
        args.interpolation_factor,
        args.mu,
        wigner_seitz=not args.no_wigner_seitz,
    )
    write_html(fs, args.out, title=args.vasprun)
    print(
        f"wrote {args.out}: {len(fs['sheets'])} sheets "
        f"(interp x{args.interpolation_factor}, mu={args.mu} eV)"
    )


if __name__ == "__main__":
    main()
