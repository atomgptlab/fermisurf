"""Per-band Fermi surfaces and quantitative Fermi-surface descriptors.

This is the workflow used to build FermisurfDB. For a VASP ``vasprun.xml`` it
interpolates the bands near E_F, extracts every Fermi sheet and computes,
per band and spin channel:

    electrons, holes, occupied_fraction, fs_volume_A3
    area_A2, dArea_dE_A2_per_eV     sheet area and its energy derivative
    n_occupied_regions / n_empty_regions, *_percolates
    type, type_rule                 electron / hole (topology, else dA/dE)
    dos_states_eV_cell              contribution to N(E_F)
    vF_mean / range                 Fermi velocity, m/s and Hartree a.u.
    plasma_eV                       intraband (Drude) plasma energy
    topology                        components: wrap rank, genus, center
    dhva                            extremal orbits for 3 field directions:
                                    frequency F (T), band mass m*/m_e

and the totals N(E_F), bare Sommerfeld coefficient and plasma energy.

    from fermisurf.analysis import analyze
    metrics = analyze("vasprun.xml", out_dir="Al", label="Al")

or from the command line: ``fermisurf analyze vasprun.xml -o Al``.
"""

import json
from math import gcd
from pathlib import Path

import numpy as np
import spglib
from scipy import ndimage
from skimage import measure

from fermisurf import __version__
from fermisurf import core as fc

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


def field_directions(cell):
    """Cartesian unit vectors and lattice periods for 3 field directions."""
    lat = cell.lattice
    ds = spglib.get_symmetry_dataset(cell.spglib_cell(), symprec=0.1)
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
        a = iso.face_area
        vel = iso.face_velocity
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


# ------------------------------------------------------------------ plots
def periodic_labels(mask):
    """Label connected components (6-connectivity) of a periodic grid."""
    lab, n = ndimage.label(mask)
    if n == 0:
        return lab, 0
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
        for x, y in set(zip(a[sel].tolist(), b[sel].tolist())):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry
    roots = np.array([find(i) for i in range(n + 1)])
    uniq = {r: k + 1 for k, r in enumerate(sorted(set(roots[1:].tolist())))}
    remap = np.zeros(n + 1, dtype=np.int32)
    for i in range(1, n + 1):
        remap[i] = uniq[roots[i]]
    return remap[lab], len(uniq)


def euler_characteristic(x):
    """Euler characteristic of the union of closed voxel cubes, periodic."""

    def anyroll(shifts):
        out = np.zeros_like(x)
        for sh in shifts:
            out |= np.roll(x, sh, axis=(0, 1, 2))
        return int(out.sum())

    o = (0, 1)
    v = anyroll([(a, b, c) for a in o for b in o for c in o])
    e = (
        anyroll([(0, b, c) for b in o for c in o])
        + anyroll([(a, 0, c) for a in o for c in o])
        + anyroll([(a, b, 0) for a in o for b in o])
    )
    f = (
        anyroll([(0, 0, c) for c in o])
        + anyroll([(0, b, 0) for b in o])
        + anyroll([(a, 0, 0) for a in o])
    )
    return v - e + f - int(x.sum())


def wrap_rank(x):
    """Number of independent lattice directions a periodic component spans
    (0 = closed, 1 = tube/cylinder-like, 2 = slab, 3 = network)."""
    _, c2 = periodic_labels(np.tile(x, (2, 2, 2)))
    return int(round(np.log2(8 / max(c2, 1))))


def sheet_topology(grid, level, rec, hs_points, tol=0.04, max_comp=24):
    """Topology of one band's occupied (E < E_F) and empty regions.

    For each periodic connected component: volume fraction, wrap rank
    (0 closed pocket ... 3 open network), total genus of its boundary
    surfaces (b - chi; chi: Euler characteristic of the solid region,
    b: number of boundary surfaces), and for closed pockets the centre
    mean) matched to the nearest labelled high-symmetry k-point.
    """
    inv = np.linalg.inv(rec)
    bmin = min(np.linalg.norm(rec, axis=1))
    n = np.array(grid.shape)
    occ = grid < level
    labs = {}
    for side, mask in (("occupied", occ), ("empty", ~occ)):
        labs[side] = periodic_labels(mask)
    out = {}
    for side, other in (("occupied", "empty"), ("empty", "occupied")):
        lab, nc = labs[side]
        olab = labs[other][0]
        comps = []
        sizes = np.bincount(lab.ravel())[1:]
        for c in np.argsort(-sizes)[:max_comp] + 1:
            x = lab == c
            r = wrap_rank(x)
            grown = x.copy()
            for ax in range(3):
                for sh in (1, -1):
                    grown |= np.roll(x, sh, axis=ax)
            nb = len(set(np.unique(olab[grown & ~x]).tolist()) - {0})
            rec_c = {
                "volume_fraction": float(x.mean()),
                "wrap_rank": r,
                # total genus of its boundary surfaces: sum g = b - chi
                "genus": nb - euler_characteristic(x),
                "n_boundary_surfaces": nb,
                "centre": None,
            }
            if r == 0:
                idx = np.argwhere(x) / n
                cf = np.angle(np.exp(2j * np.pi * idx).mean(axis=0))
                cc = (cf / (2 * np.pi)) @ rec
                best, name = 1e9, "general"
                for lab_k, pt in hs_points:
                    d = (cc - pt) @ inv
                    d = (d - np.round(d)) @ rec
                    dn = float(np.linalg.norm(d))
                    if dn < best:
                        best, name = dn, lab_k
                rec_c["centre"] = name if best <= tol * bmin else "general"
            comps.append(rec_c)
        out[side] = {"n_components": nc, "components": comps}
    return out


# ------------------------------------------------------------------- main


def _formula(symbols):
    """Reduced formula in order of first appearance, e.g. Al, MgB2."""
    counts = {}
    for x in symbols:
        counts[x] = counts.get(x, 0) + 1
    g = 0
    for v in counts.values():
        g = gcd(g, v)
    return "".join(
        f"{k}{v // g if v // g > 1 else ''}" for k, v in counts.items()
    )


def analyze(
    vasprun,
    out_dir=None,
    label=None,
    interpolation_factor=5.0,
    spin="auto",
    window=1.5,
    plots=True,
    dhva_orbits=True,
    verbose=False,
):
    """Fermi-surface descriptors of a VASP calculation.

    Parameters
    ----------
    vasprun : path to ``vasprun.xml``.
    out_dir : if given, write ``metrics.json`` (and images if ``plots``).
    label : name used in file names (default: reduced formula).
    interpolation_factor : BoltzTraP2 star functions per irreducible k-point.
    spin : ``"auto"`` (default: both channels, degeneracy 1, if the two
        spin channels differ; else one channel, degeneracy 2), ``"both"``
        or ``"up"`` (spin-up channel only, degeneracy 2).
    window : keep bands within this many eV of E_F.
    plots : write per-band PNG images and an interactive HTML view.
    dhva_orbits : compute dHvA extremal orbits (the slowest step).

    Returns
    -------
    dict with run information, a list ``bands`` (one entry per sheet)
    and ``totals``; the same content as ``metrics.json``.
    """
    log = print if verbose else (lambda *a, **k: None)
    if spin not in ("auto", "both", "up"):
        raise ValueError("spin must be 'auto', 'both' or 'up'")
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        plots = False
    vasprun = str(vasprun)
    cell, kpts, eig, ef, info = fc.read_vasprun(vasprun)
    formula = _formula(cell.symbols)
    if label is None:
        label = formula
    # keep only bands within +-window of E_F (memory); lo = bands below
    lo, eig = fc.trim_bands(eig, ef, window)
    if spin == "auto":  # one channel if the run is not spin-polarized
        same = len(eig) == 2 and np.abs(eig[0] - eig[1]).max() < 0.01
        spin = "up" if same or len(eig) == 1 else "both"
    if spin == "up":
        eig = eig[:1]
    grids, vels = fc.interpolate(cell, kpts, eig, interpolation_factor)
    n = np.array(grids[0].shape[1:])
    degeneracy = 2 if len(eig) == 1 else 1
    spin_pol = len(eig) > 1
    rec = cell.reciprocal  # rows, includes 2*pi
    vcell = cell.volume
    natoms = len(cell.symbols)
    bz_volume = float(abs(np.linalg.det(rec)))
    sg, dirs = field_directions(cell)
    hs_points, hs_canon = fc.high_symmetry_points(cell)
    ws = fc.WignerSeitz(rec)
    labels = [(k, c) for k, c in hs_canon if ws.contains(c[None], 1e-4)[0]]

    out = {
        "vasprun": str(Path(vasprun).resolve()),
        "label": label,
        "formula": formula,
        "spacegroup": sg,
        "natoms": natoms,
        "lattice_abc_A": cell.abc,
        "potcar": info["potcar"],
        "nelect": info["nelect"],
        "ispin_file": info["ispin"],
        "spin_mode": spin,
        "efermi_eV": ef,
        "bands_below_window": lo,
        "interpolation_factor": interpolation_factor,
        "mesh": n.tolist(),
        "bz_volume_A3": bz_volume,
        "dhva_directions": list(dirs),
        "ws_cell_plots": True,
        "code": "fermisurf",
        "code_version": f"fermisurf {__version__}",
        "bands": [],
    }

    total_e, n_tot, wp2_tot = 0.0, 0.0, np.zeros((3, 3))
    all_sheets, html_sheets = [], []
    for si, bands in enumerate(grids):
        occ_all = (bands < ef).reshape(len(bands), -1).mean(axis=1)
        total_e += degeneracy * (occ_all.sum() + lo)
        sfx = ("_spinup" if si == 0 else "_spindown") if spin_pol else ""
        for idx in range(len(bands)):
            grid = bands[idx]
            if not grid.min() < ef < grid.max():
                continue
            surf = fc.isosurface(grid, ef, rec, vels[si][idx])
            if not len(surf.faces):
                continue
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
            vnorm = np.linalg.norm(surf.face_velocity, axis=1)
            vmean = float(np.average(vnorm, weights=surf.face_area))
            nb, hw, wp2 = surface_integrals([surf], degeneracy, vcell)
            n_tot += nb
            wp2_tot += np.array(wp2)
            rec_b = {
                "band": idx + lo + 1,
                "spin": (("up" if si == 0 else "down") if spin_pol else None),
                "type": typ,
                "type_rule": how,
                "occupied_fraction": occ,
                "electrons": degeneracy * occ,
                "holes": degeneracy * (1 - occ),
                "fs_volume_A3": occ * bz_volume,
                "area_A2": surf.area,
                "dArea_dE_A2_per_eV": dS,
                "n_occupied_regions": n_occ,
                "n_empty_regions": n_emp,
                "occupied_percolates": bool(occ_perc),
                "empty_percolates": bool(emp_perc),
                "n_sheet_pieces_in_cell": surf.n_pieces(),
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
            try:
                rec_b["topology"] = sheet_topology(grid, ef, rec, hs_points)
            except Exception as e:  # noqa: BLE001
                rec_b["topology_error"] = repr(e)
            if not not dhva_orbits:
                rec_b["dhva"] = dhva(BandField(grid, rec), ef, rec, dirs)
            out["bands"].append(rec_b)
            nf = {k: len(v) for k, v in rec_b.get("dhva", {}).items()}
            log(
                f"band {idx + lo + 1}{sfx}: {typ} ({how}) "
                f"e={rec_b['electrons']:.4f} area={rec_b['area_A2']:.3f} "
                f"regions occ/empty={n_occ}/{n_emp} N={nb:.4f}/eV "
                f"vF={rec_b['vF_mean_au']:.3f}au dHvA={nf}"
            )

            if not plots:
                continue
            col = fc.BAND_COLORS[len(all_sheets) % len(fc.BAND_COLORS)]
            tri, vn = fc.ws_isosurface(grid, ef, rec, ws, vels[si][idx])
            all_sheets.append((tri, None, col))
            stem = out_dir / f"band{idx + lo + 1}_{label}{sfx}"
            fc.plot_png(f"{stem}.png", [(tri, None, col)], ws, labels)
            fc.plot_png(
                f"{stem}_velocity.png",
                [(tri, vn, col)],
                ws,
                labels,
                color_velocity=True,
            )
            tri_c, _ = fc.ws_isosurface(grid, ef, rec, ws, step=2)
            html_sheets.append((tri_c, f"band {idx + lo + 1}{sfx}", col))

    if not not plots and all_sheets:
        fc.plot_png(out_dir / f"all_{label}.png", all_sheets, ws, labels)
        try:
            fc.plot_html(
                out_dir / f"all_{label}.html",
                html_sheets,
                ws,
                labels,
                title=label,
            )
        except ImportError:
            pass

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
    if out_dir is not None:
        (out_dir / "metrics.json").write_text(json.dumps(out, indent=2))
    log("totals", json.dumps(out["totals"]))
    return out
