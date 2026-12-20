"""Per-band Fermi surfaces + quantitative metrics from a VASP vasprun.xml.

    python per_band_fermi.py --vasprun vasprun.xml --element Al --out-dir Al
    python per_band_fermi.py ... --spin up    # one channel, x2 degeneracy

Band numbers are 1-based VASP indices. For every band crossing E_F writes
    band<N>_<El>[_spinup|_spindown].png        Fermi surface sheet
    band<N>_<El>[...]_velocity.png             colored by |v_F|
    all_<El>.png / all_<El>.html               all bands together
    metrics.json                               per-band metrics

Metrics per band (and spin channel)
    electrons, holes, occupied_fraction, fs_volume_A3
    area_A2                     Fermi-surface area (Angstrom^-2, 2*pi incl.)
    n_occupied_regions / n_empty_regions, *_percolates
                                topology on the periodic k-mesh
    type                        electron / hole (topology, then dArea/dE)
    dos_states_eV_cell          band contribution to N(E_F)
    vF_mean / range             Fermi velocity, m/s and Hartree a.u.
    plasma_eV                   intraband (Drude) plasma energy, isotropic
    dhva                        extremal orbits for 3 field directions:
                                area, frequency F (T), cyclotron mass m*/m_e
Totals: N(E_F), Sommerfeld gamma (bare band value), plasma energy.
"""

import argparse
import multiprocessing.sharedctypes  # noqa: F401  (IFermi uses it unimported)
import json
from math import gcd
from pathlib import Path

import matplotlib
import numpy as np
import spglib
from scipy import ndimage
from skimage import measure

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import ifermi.plot as _ifplot  # noqa: E402
from ifermi.interpolate import FourierInterpolator  # noqa: E402
from ifermi.plot import FermiSurfacePlotter  # noqa: E402
from ifermi.surface import FermiSurface  # noqa: E402
from pymatgen.electronic_structure.core import Spin  # noqa: E402
from pymatgen.io.vasp.outputs import Vasprun  # noqa: E402

# IFermi 0.3.8 passes shrink= twice to fig.colorbar (matplotlib error)
_ifplot._mpl_cbar_style.pop("shrink", None)

HBAR_JS = 1.054571817e-34
HBAR_EVS = 6.582119569e-16
E_CHARGE = 1.602176634e-19
EPS0 = 8.8541878128e-12
M_E = 9.1093837015e-31
AU_VELOCITY = 2.18769126e6  # m/s per Hartree atomic unit of velocity
F_PER_A2 = 1e20 * HBAR_JS / (2 * np.pi * E_CHARGE)  # dHvA tesla per A^-2
MSTAR = HBAR_JS**2 / (2 * np.pi * M_E) * 1e20 / E_CHARGE  # per (A^-2/eV)
GAMMA_PER_DOS = 2.3566  # mJ/mol/K^2 per state/eV/atom (both spins incl.)


# ----------------------------------------------------------------- grids
def band_grid(energies, kfrac, n):
    idx = np.mod(np.rint(kfrac * n).astype(int), n)
    grid = np.full(n, np.nan)
    grid[idx[:, 0], idx[:, 1], idx[:, 2]] = energies
    if np.isnan(grid).any():
        raise ValueError("interpolated k-mesh is not a full uniform grid")
    return grid


def periodic_components(mask):
    """Connected components of a boolean grid with periodic boundaries."""
    lab, n = ndimage.label(mask)
    if n == 0:
        return 0
    parent = np.arange(n + 1)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for ax in range(3):
        a = np.take(lab, 0, axis=ax).ravel()
        b = np.take(lab, -1, axis=ax).ravel()
        sel = (a > 0) & (b > 0)
        for i, j in set(zip(a[sel].tolist(), b[sel].tolist())):
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
    return len({find(i) for i in range(1, n + 1)})


def percolates(mask, c1=None):
    """True if some component connects to its own periodic image."""
    c1 = periodic_components(mask) if c1 is None else c1
    if c1 == 0:
        return False
    return periodic_components(np.tile(mask, (2, 2, 2))) < 8 * c1


def grid_area(grid, level, rec):
    g = np.pad(grid, ((0, 1), (0, 1), (0, 1)), mode="wrap")
    if not g.min() < level < g.max():
        return 0.0
    v, f, _, _ = measure.marching_cubes(g, level)
    return float(measure.mesh_surface_area((v / grid.shape) @ rec, f))


# ------------------------------------------------------------------ dHvA
class BandField:
    """Periodic cubic-spline E(k) of one band, k in Cartesian A^-1."""

    def __init__(self, grid, rec):
        self.n = np.array(grid.shape, float)
        self.coef = ndimage.spline_filter(grid, order=3, mode="grid-wrap")
        self.inv = np.linalg.inv(rec)

    def __call__(self, k):
        idx = ((k.reshape(-1, 3) @ self.inv) * self.n).T
        e = ndimage.map_coordinates(
            self.coef, idx, order=3, mode="grid-wrap", prefilter=False
        )
        return e.reshape(k.shape[:-1])


def field_directions(structure):
    """Cartesian unit vectors and lattice periods for 3 field directions."""
    lat = structure.lattice.matrix
    cell = (lat, structure.frac_coords, [s.specie.Z for s in structure])
    ds = spglib.get_symmetry_dataset(cell, symprec=0.1)
    sg = ds.number
    A = lat.T  # columns = primitive real-space vectors
    conv = A @ np.linalg.inv(ds.transformation_matrix)
    if sg >= 195:
        names = {"[100]": (1, 0, 0), "[110]": (1, 1, 0), "[111]": (1, 1, 1)}
    elif 168 <= sg <= 194:
        names = {"[001]": (0, 0, 1), "[100]": (1, 0, 0), "[120]": (1, 2, 0)}
    else:
        names = {"[001]": (0, 0, 1), "[100]": (1, 0, 0), "[110]": (1, 1, 0)}
    out = {}
    for name, uvw in names.items():
        r = conv @ np.array(uvw, float)
        f = np.linalg.solve(A, r)
        g = f / np.abs(f).max()
        for m in range(1, 49):
            if np.allclose(m * g, np.rint(m * g), atol=1e-3):
                v = np.rint(m * g).astype(int)
                break
        else:
            v = np.rint(f).astype(int)
        div = gcd(*[abs(int(x)) for x in v if x]) or 1
        R = A @ (v // div)
        out[name] = (r / np.linalg.norm(r), 2 * np.pi / np.linalg.norm(R))
    return sg, out


def _plane_orbits(field, level, origin, e1, e2, half, npix):
    u = np.linspace(-half, half, npix)
    dk = u[1] - u[0]
    K = origin + u[:, None, None] * e1 + u[None, :, None] * e2
    Z = field(K)
    out = []
    for c in measure.find_contours(Z, level):
        if len(c) < 6 or not np.allclose(c[0], c[-1]):
            continue
        if c.min() <= 1 or c.max() >= npix - 2:
            continue
        x, y = c[:, 0], c[:, 1]
        a = 0.5 * abs(x[:-1] @ y[1:] - x[1:] @ y[:-1]) * dk * dk
        cen = c.mean(0) * dk - half
        out.append((a, cen))
    return out


def _local_area(field, level, h, n, e1, e2, cen, size):
    """Zoomed re-trace of the orbit nearest `cen` (in-plane coords)."""
    origin = h * n + cen[0] * e1 + cen[1] * e2
    orbs = _plane_orbits(field, level, origin, e1, e2, size, 241)
    if not orbs:
        return None
    return min(orbs, key=lambda o: np.linalg.norm(o[1]))[0]


def dhva(field, level, rec, directions, nplanes=48, res=160, de=0.01):
    bmax = np.linalg.norm(rec, axis=1).max()
    half = 1.5 * bmax
    npix = int(2 * half / (bmax / res))
    dk = 2 * half / (npix - 1)
    result = {}
    for name, (n, period) in directions.items():
        e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        dh = period / nplanes
        hs = np.arange(-0.5 * period - 2 * dh, 0.5 * period + 2.5 * dh, dh)
        chains, active = [], []
        for h in hs:
            orbs = _plane_orbits(field, level, h * n, e1, e2, half, npix)
            new_active, used = [], set()
            pairs = []
            for ci, ch in enumerate(active):
                for oi, (a, c) in enumerate(orbs):
                    r = 0.35 * np.sqrt(ch["A"][-1] / np.pi) + 3 * dk
                    d = np.linalg.norm(c - ch["c"][-1])
                    ratio = a / max(ch["A"][-1], 1e-12)
                    if d < r and 0.6 < ratio < 1.6:
                        pairs.append((d, ci, oi))
            taken_c = set()
            for d, ci, oi in sorted(pairs):
                if ci in taken_c or oi in used:
                    continue
                taken_c.add(ci)
                used.add(oi)
                ch = active[ci]
                ch["h"].append(h)
                ch["A"].append(orbs[oi][0])
                ch["c"].append(orbs[oi][1])
                new_active.append(ch)
            for oi, (a, c) in enumerate(orbs):
                if oi not in used:
                    ch = {"h": [h], "A": [a], "c": [c]}
                    chains.append(ch)
                    new_active.append(ch)
            active = new_active
        extrema = []
        for ch in chains:
            A = ch["A"]
            for j in range(1, len(A) - 1):
                d1, d2 = A[j] - A[j - 1], A[j + 1] - A[j]
                if d1 * d2 >= 0:
                    continue
                den = A[j - 1] - 2 * A[j] + A[j + 1]
                off = 0.5 * (A[j - 1] - A[j + 1]) / den if den else 0.0
                off = float(np.clip(off, -0.5, 0.5))
                h_ext = ch["h"][j] + off * dh
                if not -0.5 * period <= h_ext < 0.5 * period:
                    continue
                cen = ch["c"][j]
                size = 1.6 * np.sqrt(A[j] / np.pi) + 4 * dk
                a0 = _local_area(field, level, h_ext, n, e1, e2, cen, size)
                ap = _local_area(
                    field, level + de, h_ext, n, e1, e2, cen, size * 1.2
                )
                am = _local_area(
                    field, level - de, h_ext, n, e1, e2, cen, size * 1.2
                )
                a_ext = (
                    a0
                    if a0 is not None
                    else A[j] - 0.25 * (A[j - 1] - A[j + 1]) * off
                )
                mstar = (
                    MSTAR * (ap - am) / (2 * de)
                    if ap is not None and am is not None
                    else None
                )
                extrema.append(
                    {
                        "kind": "max" if den < 0 else "min",
                        "area_A2": float(a_ext),
                        "F_T": float(a_ext * F_PER_A2),
                        "mstar": None if mstar is None else float(mstar),
                        "carrier": (
                            None
                            if mstar is None
                            else ("electron" if mstar > 0 else "hole")
                        ),
                        "h_frac_period": float(h_ext / period),
                    }
                )
        # symmetry / translation copies give the same frequency
        uniq = []
        for e in sorted(extrema, key=lambda x: x["F_T"]):
            if (
                uniq
                and abs(e["F_T"] - uniq[-1]["F_T"]) <= 0.01 * e["F_T"]
                and e["kind"] == uniq[-1]["kind"]
            ):
                continue
            uniq.append(e)
        result[name] = uniq
    return result


# ----------------------------------------------------- surface integrals
def surface_integrals(isos, degeneracy, vcell):
    """Band DOS at E_F (states/eV/cell) and isotropic plasma energy (eV)."""
    n_ef, wp = 0.0, np.zeros((3, 3))
    for iso in isos:
        v = iso.vertices[iso.faces]
        a = 0.5 * np.linalg.norm(
            np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1
        )
        vel = iso.properties
        vn = np.linalg.norm(vel, axis=1)
        ok = vn > 1e3
        n_ef += np.sum(a[ok] / (HBAR_EVS * 1e10 * vn[ok]))
        wp += np.einsum("f,fi,fj->ij", a[ok] / vn[ok], vel[ok], vel[ok])
    pref = degeneracy / (2 * np.pi) ** 3
    n_ef *= pref * vcell
    # omega_p^2 = e^2/(eps0 V) * g/(2pi)^3 * V int dS v v / (hbar |v|)
    wp2 = E_CHARGE**2 / EPS0 * pref * wp * 1e20 / HBAR_JS
    hw = HBAR_EVS * np.sqrt(max(np.trace(wp2) / 3, 0.0))
    return float(n_ef), float(hw), (HBAR_EVS**2 * wp2).tolist()


def trim_bands(bs, window):
    """Drop bands entirely outside E_F +- window; return (n_below, bs)."""
    from pymatgen.electronic_structure.bandstructure import BandStructure

    ef = bs.efermi
    keep = set()
    for b in bs.bands.values():
        keep |= {
            i
            for i in range(len(b))
            if b[i].min() < ef + window and b[i].max() > ef - window
        }
    lo, hi = min(keep), max(keep)
    kfrac = np.array([k.frac_coords for k in bs.kpoints])
    new = BandStructure(
        kfrac,
        {s: b[lo : hi + 1] for s, b in bs.bands.items()},
        bs.lattice_rec,
        ef,
        structure=bs.structure,
    )
    return lo, new


# ------------------------------------------------------------------ plots
def save_mpl(plotter, fn, **kw):
    plotter.get_plot(plot_type="matplotlib", **kw)
    plt.savefig(fn, dpi=110, bbox_inches="tight")
    plt.close("all")


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vasprun", required=True)
    ap.add_argument("--element", required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    ap.add_argument("--interpolation-factor", type=float, default=5)
    ap.add_argument(
        "--spin",
        choices=["both", "up"],
        default="both",
        help="up: use spin-up channel only, degeneracy 2",
    )
    ap.add_argument(
        "--window",
        type=float,
        default=1.5,
        help="keep bands within this many eV of E_F",
    )
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--no-dhva", action="store_true")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    vr = Vasprun(a.vasprun, parse_potcar_file=False)
    bs = vr.get_band_structure()
    # keep only bands within +-window of E_F (memory); lo = bands below
    lo, bs = trim_bands(bs, a.window)
    dense, vel = FourierInterpolator(bs).interpolate_bands(
        a.interpolation_factor, return_velocities=True
    )
    kfrac = np.array([k.frac_coords for k in dense.kpoints])
    n = np.array([len(np.unique(np.round(kfrac[:, i], 6))) for i in range(3)])
    # Metrics use the reciprocal-cell surface: IFermi 0.3.8's Wigner-Seitz
    # mode drops whole sheets for some meshes (e.g. the Li/Na/K sphere).
    fs = FermiSurface.from_band_structure(
        dense,
        wigner_seitz=False,
        property_data=vel,
        property_kpoints=kfrac,
        calculate_dimensionality=True,
    )
    fs_ws = FermiSurface.from_band_structure(
        dense,
        wigner_seitz=True,
        property_data=vel,
        property_kpoints=kfrac,
    )

    def band_areas(f):
        return {
            (s, i.band_idx): 0.0
            for s in f.isosurfaces
            for i in f.isosurfaces[s]
        } | {
            (s, b): sum(i.area for i in f.isosurfaces[s] if i.band_idx == b)
            for s in f.isosurfaces
            for b in {i.band_idx for i in f.isosurfaces[s]}
        }

    ar, aw = band_areas(fs), band_areas(fs_ws)
    ws_ok = set(ar) == set(aw) and all(
        abs(aw[k] - ar[k]) <= 0.02 * max(ar[k], 1e-9) for k in ar
    )
    fs_plot = fs_ws if ws_ok else fs
    spins = list(fs.isosurfaces) if a.spin == "both" else [Spin.up]
    degeneracy = 2 if len(spins) == 1 else 1
    spin_pol = len(spins) > 1
    rec = dense.lattice_rec.matrix  # rows, includes 2*pi
    vcell = dense.structure.volume
    natoms = len(dense.structure)
    ef = dense.efermi
    sg, dirs = field_directions(dense.structure)

    out = {
        "vasprun": str(Path(a.vasprun).resolve()),
        "element": a.element,
        "spacegroup": sg,
        "natoms": natoms,
        "lattice_abc_A": list(dense.structure.lattice.abc),
        "potcar": vr.potcar_symbols,
        "nelect": vr.parameters.get("NELECT"),
        "ispin_file": len(fs.isosurfaces),
        "spin_mode": a.spin,
        "efermi_eV": ef,
        "bands_below_window": lo,
        "interpolation_factor": a.interpolation_factor,
        "mesh": n.tolist(),
        "bz_volume_A3": dense.lattice_rec.volume,
        "dhva_directions": list(dirs),
        "ws_cell_plots": ws_ok,
        "bands": [],
    }

    plotter = FermiSurfacePlotter(fs_plot)
    if not a.no_plots:
        sp = None if spin_pol else spins[0]
        save_mpl(
            plotter,
            a.out_dir / f"all_{a.element}.png",
            spin=sp,
            color_properties=False,
        )
        fs_dec = FermiSurface.from_band_structure(
            dense, wigner_seitz=ws_ok, decimate_factor=0.3
        )
        FermiSurfacePlotter(fs_dec).get_plot(
            plot_type="plotly", spin=sp
        ).write_html(
            a.out_dir / f"all_{a.element}.html", include_plotlyjs="cdn"
        )

    total_e, n_tot, wp2_tot = 0.0, 0.0, np.zeros((3, 3))
    for s in spins:
        bands = dense.bands[s]
        occ_all = (bands < ef).mean(axis=1)
        total_e += degeneracy * (occ_all.sum() + lo)
        sfx = ("_spinup" if s == Spin.up else "_spindown") if spin_pol else ""
        for idx in sorted({iso.band_idx for iso in fs.isosurfaces[s]}):
            isos = [i for i in fs.isosurfaces[s] if i.band_idx == idx]
            grid = band_grid(bands[idx], kfrac, n)
            occ = float(occ_all[idx])
            occ_mask = grid < ef
            n_occ = periodic_components(occ_mask)
            n_emp = periodic_components(~occ_mask)
            occ_perc = percolates(occ_mask, n_occ)
            emp_perc = percolates(~occ_mask, n_emp)
            dS = (
                grid_area(grid, ef + 0.02, rec)
                - grid_area(grid, ef - 0.02, rec)
            ) / 0.04
            if emp_perc and not occ_perc:
                typ, how = "electron", "topology"
            elif occ_perc and not emp_perc:
                typ, how = "hole", "topology"
            else:
                typ, how = ("electron" if dS > 0 else "hole"), "dArea/dE"
            vnorm = np.concatenate([i.properties_norms for i in isos])
            areas = np.array([i.area for i in isos])
            vmean = float(
                np.average(
                    [i.average_properties(norm=True) for i in isos],
                    weights=areas,
                )
            )
            nb, hw, wp2 = surface_integrals(isos, degeneracy, vcell)
            n_tot += nb
            wp2_tot += np.array(wp2)
            rec_b = {
                "band": idx + lo + 1,
                "spin": (
                    ("up" if s == Spin.up else "down") if spin_pol else None
                ),
                "type": typ,
                "type_rule": how,
                "occupied_fraction": occ,
                "electrons": degeneracy * occ,
                "holes": degeneracy * (1 - occ),
                "fs_volume_A3": occ * dense.lattice_rec.volume,
                "area_A2": float(areas.sum()),
                "dArea_dE_A2_per_eV": dS,
                "n_occupied_regions": n_occ,
                "n_empty_regions": n_emp,
                "occupied_percolates": bool(occ_perc),
                "empty_percolates": bool(emp_perc),
                "n_sheet_pieces_in_cell": len(isos),
                "dos_states_eV_cell": nb,
                "plasma_eV": hw,
                "vF_mean_ms": vmean,
                "vF_range_ms": [float(vnorm.min()), float(vnorm.max())],
                "vF_mean_au": vmean / AU_VELOCITY,
                "vF_range_au": [
                    float(vnorm.min() / AU_VELOCITY),
                    float(vnorm.max() / AU_VELOCITY),
                ],
            }
            if not a.no_dhva:
                rec_b["dhva"] = dhva(BandField(grid, rec), ef, rec, dirs)
            out["bands"].append(rec_b)
            nf = {k: len(v) for k, v in rec_b.get("dhva", {}).items()}
            print(
                f"band {idx + lo + 1}{sfx}: {typ} ({how}) "
                f"e={rec_b['electrons']:.4f} area={rec_b['area_A2']:.3f} "
                f"regions occ/empty={n_occ}/{n_emp} N={nb:.4f}/eV "
                f"vF={rec_b['vF_mean_au']:.3f}au dHvA={nf}",
                flush=True,
            )

            if a.no_plots:
                continue
            stem = a.out_dir / f"band{idx + lo + 1}_{a.element}{sfx}"
            kw = dict(spin=s, plot_index={s: [idx]})
            save_mpl(plotter, f"{stem}.png", color_properties=False, **kw)
            save_mpl(
                plotter, f"{stem}_velocity.png", color_properties=True, **kw
            )

    hw_tot = HBAR_EVS * np.sqrt(
        max(np.trace(np.array(wp2_tot) / HBAR_EVS**2) / 3, 0.0)
    )
    out["totals"] = {
        "electron_count_from_bands": total_e,
        "dos_EF_states_eV_cell": n_tot,
        "dos_EF_states_eV_atom": n_tot / natoms,
        "gamma_band_mJ_mol_K2": GAMMA_PER_DOS * n_tot / natoms,
        "plasma_eV": float(hw_tot),
    }
    (a.out_dir / "metrics.json").write_text(json.dumps(out, indent=2))
    print("totals", json.dumps(out["totals"]), flush=True)


if __name__ == "__main__":
    main()
