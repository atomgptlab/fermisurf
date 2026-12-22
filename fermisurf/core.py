"""Fermi-surface toolkit: vasprun parsing, interpolation, zone clipping.

Dependencies: numpy, scipy, scikit-image, spglib, BoltzTraP2 (+ its ase),
matplotlib; optional: plotly (HTML), jarvis-tools (k-point labels).

    cell, kpts, eigs, ef, info = read_vasprun("vasprun.xml")
    lo, eigs = trim_bands(eigs, ef, 1.5)
    grids, vels = interpolate(cell, kpts, eigs, factor=5)
    surf = isosurface(grids[0][i], ef, cell.reciprocal, vels[0][i])
    ws = WignerSeitz(cell.reciprocal)
    tris = ws_isosurface(grids[0][i], ef, cell.reciprocal, ws)

Conventions: reciprocal lattice rows include 2*pi (1/Angstrom); band
energies in eV; velocities in m/s; band grids are periodic arrays with
grid[i, j, k] = E(k = (i/n0, j/n1, k/n2)).
"""

import gzip
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
import spglib
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Voronoi
from skimage import measure

BOHR_M = 5.29177210903e-11
AU_TIME_S = 2.4188843265857e-17
AU_VELOCITY = BOHR_M / AU_TIME_S  # m/s


# --------------------------------------------------------------- structure
@dataclass
class Cell:
    lattice: np.ndarray  # rows, Angstrom
    frac: np.ndarray
    symbols: list

    @property
    def numbers(self):
        return [_Z[s] for s in self.symbols]

    @property
    def volume(self):
        return float(abs(np.linalg.det(self.lattice)))

    @property
    def reciprocal(self):
        return 2 * np.pi * np.linalg.inv(self.lattice).T

    @property
    def abc(self):
        return np.linalg.norm(self.lattice, axis=1).tolist()

    def spglib_cell(self):
        return (self.lattice, self.frac, self.numbers)


_SYMBOLS = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe "
    "Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn "
    "Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W "
    "Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf "
    "Es Fm Md No Lr"
).split()
_Z = {s: i for i, s in enumerate(_SYMBOLS)}


# ----------------------------------------------------------------- vasprun
def _varray(el):
    return np.array([[float(x) for x in v.text.split()] for v in el])


def read_vasprun(path):
    """Parse the parts of vasprun.xml needed for Fermi surfaces.

    ``path`` may be gzip-compressed (``.gz``).
    Returns (cell, kpoints, eigenvalues, efermi, info): kpoints (nk, 3)
    fractional (irreducible set as written by VASP), eigenvalues a list
    over spin channels of (nbands, nk) arrays in eV.
    """
    symbols, potcar, atype, params = [], [], [], {}
    kpoints = lattice = frac = efermi = None
    eig = None
    depth_calc = 0
    src = gzip.open(path, "rb") if str(path).endswith(".gz") else path
    for ev, el in ET.iterparse(src, events=("start", "end")):
        tag = el.tag
        if ev == "start":
            if tag == "calculation":
                depth_calc += 1
            continue
        if tag == "kpoints" and kpoints is None and depth_calc == 0:
            for va in el.findall("varray"):
                if va.get("name") == "kpointlist":
                    kpoints = _varray(va)
        elif tag == "atominfo":
            for arr in el.findall("array"):
                rows = arr.find("set").findall("rc")
                cols = [[c.text.strip() for c in r.findall("c")] for r in rows]
                if arr.get("name") == "atoms":
                    symbols = [c[0] for c in cols]
                    atype = [int(c[1]) - 1 for c in cols]
                elif arr.get("name") == "atomtypes":
                    potcar = [c[-1] for c in cols]
        elif tag == "parameters":
            for i in el.iter("i"):
                if i.get("name") in ("NELECT", "ISPIN", "NBANDS"):
                    params[i.get("name")] = float(i.text)
        elif tag == "structure" and el.get("name") == "finalpos":
            for va in el.iter("varray"):
                if va.get("name") == "basis":
                    lattice = _varray(va)
                elif va.get("name") == "positions":
                    frac = _varray(va)
        elif tag == "eigenvalues" and depth_calc:
            spins = el.find("array").find("set").findall("set")
            eig = [
                np.array(
                    [
                        [float(r.text.split()[0]) for r in kp.findall("r")]
                        for kp in s.findall("set")
                    ]
                ).T
                for s in spins
            ]
            el.clear()
        elif tag == "i" and el.get("name") == "efermi":
            efermi = float(el.text)
        elif tag == "calculation":
            depth_calc -= 1
    if any(x is None for x in (kpoints, lattice, frac, efermi, eig)):
        raise ValueError(f"incomplete vasprun.xml: {path}")
    symbols = [s.strip() for s in symbols]
    # VASP sometimes writes a truncated element (e.g. "r" for Zr_sv):
    # recover it from the POTCAR label of that atom type.
    for i, sym in enumerate(symbols):
        if sym not in _Z and potcar:
            symbols[i] = _potcar_element(potcar[atype[i]])
    cell = Cell(lattice, frac, symbols)
    efermi = smart_efermi(eig, efermi)
    info = {
        "nelect": params.get("NELECT"),
        "ispin": len(eig),
        "potcar": potcar,
    }
    if src is not path:
        src.close()
    return cell, kpoints, eig, efermi, info


def _potcar_element(label):
    """Element from a POTCAR label such as 'PAW_PBE Zr_sv 04Jan2005'."""
    tok = label.split()
    name = tok[1] if len(tok) > 1 else tok[0]
    sym = name.split("_")[0].split(".")[0]
    if sym not in _Z:
        raise ValueError(f"cannot identify element from POTCAR {label!r}")
    return sym


def smart_efermi(eig, ef):
    """Move E_F to mid-gap if it falls inside a gap (insulators)."""
    allb = np.vstack(eig)
    below = allb.max(axis=1) <= ef
    above = allb.min(axis=1) >= ef
    if np.all(below | above) and below.any() and above.any():
        return float((allb[below].max() + allb[above].min()) / 2)
    return float(ef)


def trim_bands(eig, ef, window):
    """Keep bands that come within +-window of E_F; return (n_below, eig)."""
    keep = set()
    for b in eig:
        keep |= set(
            np.where(
                (b.min(axis=1) < ef + window) & (b.max(axis=1) > ef - window)
            )[0].tolist()
        )
    lo, hi = min(keep), max(keep)
    return lo, [b[lo : hi + 1] for b in eig]


# ------------------------------------------------------------ interpolation
class _Data:
    def __init__(self, kpoints, ebands, lattvec):
        self.kpoints = kpoints
        self.ebands = ebands
        self._lattvec = lattvec
        self.mommat = None
        self.magmom = None

    def get_lattvec(self):
        return self._lattvec


def interpolate(cell, kpoints, eig, factor=5.0):
    """BoltzTraP2 Fourier interpolation onto a full periodic grid.

    Returns (grids, velocities): per spin, arrays (nb, n0, n1, n2) in eV
    and (nb, n0, n1, n2, 3) in m/s (Cartesian).
    """
    from ase import Atoms
    from BoltzTraP2 import fite, sphere
    from BoltzTraP2.units import Angstrom, eV

    atoms = Atoms(
        numbers=cell.numbers,
        cell=cell.lattice,
        scaled_positions=cell.frac,
        pbc=True,
    )
    eq = sphere.get_equivalences(atoms, None, len(kpoints) * factor)
    lattvec = cell.lattice.T * Angstrom
    allv = np.vstack(eq)
    dims = 2 * np.max(np.abs(allv), axis=0) + 1
    cart = allv @ lattvec.T
    grids, vels = [], []
    for e in eig:
        coef = fite.fitde3D(_Data(kpoints, e * eV, lattvec), eq)
        g = np.empty((len(e), *dims))
        v = np.empty((len(e), *dims, 3))
        for i, c in enumerate(coef):
            eb, vb = fite.FFTev(eq, c, cart, dims)
            g[i] = np.real(eb).reshape(dims) / eV
            v[i] = np.moveaxis(np.real(vb).reshape(3, *dims), 0, -1)
        grids.append(g)
        vels.append(v * AU_VELOCITY)
    return grids, vels


# --------------------------------------------------------------- surfaces
@dataclass
class Surface:
    verts: np.ndarray  # Cartesian, 1/Angstrom
    faces: np.ndarray
    face_area: np.ndarray
    face_velocity: np.ndarray  # m/s, Cartesian

    @property
    def area(self):
        return float(self.face_area.sum())

    def n_pieces(self):
        if len(self.faces) == 0:
            return 0
        f = self.faces
        rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
        cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
        m = coo_matrix(
            (np.ones(len(rows)), (rows, cols)),
            shape=(len(self.verts),) * 2,
        )
        n, lab = connected_components(m, directed=False)
        return len(np.unique(lab[f[:, 0]]))


def periodic_sample(grid, frac, order=1):
    """Sample a periodic grid (..., components last optional) at frac."""
    n = np.array(grid.shape[:3], float)
    idx = (np.asarray(frac) * n).T
    if grid.ndim == 3:
        return ndimage.map_coordinates(
            grid, idx, order=order, mode="grid-wrap"
        )
    return np.stack(
        [
            ndimage.map_coordinates(
                grid[..., c], idx, order=order, mode="grid-wrap"
            )
            for c in range(grid.shape[-1])
        ],
        axis=-1,
    )


def _face_areas(v, f):
    t = v[f]
    return 0.5 * np.linalg.norm(
        np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1
    )


def isosurface(grid, level, rec, vel=None, step=1):
    """Isosurface of one band in the reciprocal unit cell (periodic)."""
    g = np.pad(grid, ((0, 1), (0, 1), (0, 1)), mode="wrap")
    if not g.min() < level < g.max():
        e = np.zeros((0, 3))
        return Surface(e, np.zeros((0, 3), int), np.zeros(0), e)
    v, f, _, _ = measure.marching_cubes(g, level, step_size=step)
    frac = v / np.array(grid.shape)
    cart = frac @ rec
    fv = np.zeros((len(f), 3))
    if vel is not None:
        fv = periodic_sample(vel, frac[f].mean(axis=1))
    return Surface(cart, f, _face_areas(cart, f), fv)


# ------------------------------------------------------ Wigner-Seitz cell
class WignerSeitz:
    """First Brillouin zone: facet planes, polygons and edges."""

    def __init__(self, rec):
        self.rec = rec
        r = np.arange(-2, 3)
        g = np.array(np.meshgrid(r, r, r, indexing="ij")).reshape(3, -1).T
        pts = g @ rec
        vor = Voronoi(pts)
        o = int(np.argmin(np.linalg.norm(pts, axis=1)))
        self.planes, self.facets = [], []
        for (p, q), rv in zip(vor.ridge_points, vor.ridge_vertices):
            if o not in (p, q) or -1 in rv:
                continue
            G = pts[q if p == o else p]
            self.planes.append(G)
            self.facets.append(vor.vertices[rv])
        self.planes = np.array(self.planes)
        self.vertices = np.unique(np.round(np.vstack(self.facets), 8), axis=0)

    def frac_extent(self):
        f = self.vertices @ np.linalg.inv(self.rec)
        return np.floor(f.min(axis=0) - 1e-6), np.ceil(f.max(axis=0) + 1e-6)

    def edges(self):
        out = []
        for poly in self.facets:
            c = poly.mean(axis=0)
            nrm = np.cross(poly[1] - poly[0], poly[2] - poly[0])
            e1 = poly[0] - c
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(nrm / np.linalg.norm(nrm), e1)
            ang = np.arctan2((poly - c) @ e2, (poly - c) @ e1)
            p = poly[np.argsort(ang)]
            out.extend(zip(p, np.roll(p, -1, axis=0)))
        return out

    def contains(self, k, tol=1e-6):
        g = self.planes
        return np.all(k @ g.T <= 0.5 * np.sum(g * g, axis=1) + tol, axis=-1)


def clip_triangles(t, normal, d):
    """Keep the part of triangles t (F,3,3) with x.normal <= d."""
    s = t @ normal - d  # (F,3), <=0 inside
    inside = s <= 0
    nin = inside.sum(axis=1)
    out = [t[nin == 3]]
    for k in (1, 2):
        sel = nin == k
        if not sel.any():
            continue
        tt, ss, ii = t[sel], s[sel], inside[sel]
        # rotate so that the odd vertex (alone in/out) is first
        odd = ii if k == 1 else ~ii
        first = np.argmax(odd, axis=1)
        idx = (first[:, None] + np.arange(3)) % 3
        tt = np.take_along_axis(tt, idx[:, :, None], axis=1)
        ss = np.take_along_axis(ss, idx, axis=1)
        a, b, c = tt[:, 0], tt[:, 1], tt[:, 2]
        sa, sb, sc = ss[:, :1], ss[:, 1:2], ss[:, 2:]
        pab = a + (b - a) * (sa / (sa - sb))
        pac = a + (c - a) * (sa / (sa - sc))
        if k == 1:
            out.append(np.stack([a, pab, pac], axis=1))
        else:
            out.append(np.stack([pab, b, c], axis=1))
            out.append(np.stack([pab, c, pac], axis=1))
    return np.concatenate(out, axis=0)


def ws_isosurface(grid, level, rec, ws, vel=None, step=1):
    """Triangles (F,3,3) of a band's isosurface inside the first BZ, and
    the |v| (m/s) at each triangle centre (None without vel)."""
    lo, hi = ws.frac_extent()
    reps = (hi - lo).astype(int)
    g = np.tile(grid, reps)
    g = np.pad(g, ((0, 1), (0, 1), (0, 1)), mode="wrap")
    if not g.min() < level < g.max():
        return np.zeros((0, 3, 3)), None
    v, f, _, _ = measure.marching_cubes(g, level, step_size=step)
    frac = v / np.array(grid.shape) + lo
    t = (frac @ rec)[f]
    keep = np.any(ws.contains(t), axis=1)  # cheap pre-filter
    t = t[keep]
    for G in ws.planes:
        t = clip_triangles(t, G, 0.5 * G @ G)
    t = t[
        _face_areas(t.reshape(-1, 3), np.arange(3 * len(t)).reshape(-1, 3)) > 0
    ]
    vn = None
    if vel is not None:
        c = t.mean(axis=1) @ np.linalg.inv(rec)
        vn = np.linalg.norm(periodic_sample(vel, c % 1.0), axis=1)
    return t, vn


# ------------------------------------------------- high-symmetry k-points
def point_group_cart(cell, symprec=0.1):
    """Cartesian point-group rotations of the crystal."""
    ds = spglib.get_symmetry_dataset(cell.spglib_cell(), symprec=symprec)
    A = cell.lattice.T
    Ai = np.linalg.inv(A)
    rots = {tuple(np.round(A @ r @ Ai, 6).ravel()) for r in ds.rotations}
    return [np.array(r).reshape(3, 3) for r in rots]


def _align(lat_ref, lat_in):
    """Orthogonal Q with rows(lat_ref) = M rows(lat_in) Q, M unimodular."""
    G_in = lat_in @ lat_in.T
    G_ref = lat_ref @ lat_ref.T
    r = np.array([-1, 0, 1])
    rows = np.array(np.meshgrid(r, r, r, indexing="ij")).reshape(3, -1).T
    rows = rows[np.any(rows != 0, axis=1)]
    norms = np.einsum("ij,jk,ik->i", rows, G_in, rows)
    cand = [
        rows[np.abs(norms - G_ref[i, i]) < 1e-3 * G_ref[i, i]]
        for i in range(3)
    ]
    for m0 in cand[0]:
        for m1 in cand[1]:
            if abs(m0 @ G_in @ m1 - G_ref[0, 1]) > 1e-3 * G_ref[0, 0]:
                continue
            for m2 in cand[2]:
                M = np.array([m0, m1, m2])
                if abs(round(np.linalg.det(M))) != 1:
                    continue
                if np.allclose(M @ G_in @ M.T, G_ref, atol=1e-3 * G_ref.max()):
                    B = M @ lat_in
                    return np.linalg.solve(B, lat_ref)
    return None


def high_symmetry_points(cell):
    """(label, cart) for labelled high-symmetry points and all their
    point-group images, in the Cartesian frame of `cell`; plus the
    canonical (label, cart) list for plotting. Uses jarvis-tools k-path
    tables (Setyawan-Curtarolo); empty lists if unavailable."""
    try:
        from jarvis.core.atoms import Atoms
        from jarvis.core.kpoints import Kpoints3D

        at = Atoms(
            lattice_mat=cell.lattice,
            coords=cell.frac,
            elements=cell.symbols,
            cartesian=False,
        )
        kp = Kpoints3D().high_kpath(at)["kpoints"]
        lat, _, _ = spglib.find_primitive(cell.spglib_cell(), symprec=0.1)
        Q = _align(np.asarray(lat), cell.lattice)
        if Q is None:
            return [], []
        prec = 2 * np.pi * np.linalg.inv(np.asarray(lat)).T
        ops = point_group_cart(cell)
        canon, pts = [], []
        for lab, fr in kp.items():
            name = lab.replace("\\Gamma", "G")
            c = (np.asarray(fr) @ prec) @ Q.T
            canon.append((name, c))
            pts.extend((name, op @ c) for op in ops)
        return pts, canon
    except Exception:  # noqa: BLE001
        return [], []


# ------------------------------------------------------------------ plots
BAND_COLORS = [
    "#4C72B0",
    "#DD8452",
    "#55A868",
    "#C44E52",
    "#8172B3",
    "#937860",
    "#DA8BC3",
    "#8C8C8C",
    "#CCB974",
    "#64B5CD",
]


def _shade(t, color, light=(0.4, -0.5, 0.75)):
    """Per-face RGBA of a flat colour with simple Lambert shading."""
    from matplotlib.colors import to_rgb

    nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-30
    li = np.asarray(light) / np.linalg.norm(light)
    k = 0.5 + 0.5 * np.abs(nrm @ li)
    rgb = np.clip(np.outer(k, to_rgb(color)), 0, 1)
    return np.hstack([rgb, np.ones((len(t), 1))])


def plot_png(
    fn,
    sheets,
    ws,
    labels=(),
    color_velocity=False,
    elev=20,
    azim=-60,
    dpi=110,
):
    """sheets: list of (triangles, |v| or None, color)."""
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from matplotlib.colors import Normalize
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(projection="3d")
    norm = Normalize(0, 1)
    if color_velocity:
        vs = [v for _, v, _ in sheets if v is not None and len(v)]
        if vs:
            norm = Normalize(
                min(v.min() for v in vs) / 1e5, max(v.max() for v in vs) / 1e5
            )
    for t, v, col in sheets:
        if not len(t):
            continue
        pc = Poly3DCollection(t, linewidths=0)
        if color_velocity and v is not None:
            pc.set_facecolor(cm.viridis(norm(v / 1e5)))
        else:
            pc.set_facecolor(_shade(t, col))
        pc.set_alpha(1.0)
        ax.add_collection3d(pc)
    ax.add_collection3d(
        Line3DCollection(ws.edges(), colors="k", linewidths=0.7)
    )
    for lab, c in labels:
        ax.scatter(*c, color="k", s=6, zorder=10)
        ax.text(
            *c,
            " " + lab.replace("G", "Γ"),
            fontsize=8,
            style="italic",
            zorder=10,
        )
    ax.computed_zorder = False
    lim = np.abs(ws.vertices).max()
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    if color_velocity:
        sm = cm.ScalarMappable(norm=norm, cmap="viridis")
        cb = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.02)
        cb.set_label(r"$|v_F|$ ($10^5$ m/s)")
    fig.savefig(fn, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_html(fn, sheets, ws, labels=(), title=""):
    """Interactive plotly view; sheets: list of (triangles, name, color)."""
    import plotly.graph_objects as go

    data = []
    for t, name, col in sheets:
        if not len(t):
            continue
        v = t.reshape(-1, 3)
        i = np.arange(0, len(v), 3)
        data.append(
            go.Mesh3d(
                x=v[:, 0],
                y=v[:, 1],
                z=v[:, 2],
                i=i,
                j=i + 1,
                k=i + 2,
                color=col,
                name=name,
                showlegend=True,
                flatshading=False,
            )
        )
    xs, ys, zs = [], [], []
    for a, b in ws.edges():
        xs += [a[0], b[0], None]
        ys += [a[1], b[1], None]
        zs += [a[2], b[2], None]
    data.append(
        go.Scatter3d(
            x=xs,
            y=ys,
            z=zs,
            mode="lines",
            line=dict(color="black", width=2),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    if labels:
        c = np.array([x for _, x in labels])
        data.append(
            go.Scatter3d(
                x=c[:, 0],
                y=c[:, 1],
                z=c[:, 2],
                mode="markers+text",
                text=[n.replace("G", "Γ") for n, _ in labels],
                marker=dict(size=2, color="black"),
                showlegend=False,
            )
        )
    fig = go.Figure(data)
    ax = dict(visible=False)
    fig.update_layout(
        title=title,
        scene=dict(xaxis=ax, yaxis=ax, zaxis=ax, aspectmode="data"),
        margin=dict(l=0, r=0, t=30, b=0),
    )
    if fn:
        fig.write_html(fn, include_plotlyjs="cdn")
    return fig
