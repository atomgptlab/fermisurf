# JARVIS-DFT Fermi surfaces vs the HZDR Fermi Surface Explorer

DFT Fermi surfaces for the elemental metals in `../hzdr_fermisurf/`, computed
from JARVIS-DFT `vasprun.xml` files (OptB88vdW). They are compared with the
HZDR images and labels.

## Pipeline (`../jarvis_fermi_test/`)

| Script | Role |
|---|---|
| `match_jids.py` | picks a JARVIS ID per HZDR entry: same space group, primitive cell, closest lattice constant, raw files available → `jid_map.json` |
| `run_all.py` | downloads the raw archive and runs `per_band_fermi.py` for each entry (was run on spark4) |
| `per_band_fermi.py` | BoltzTraP2 Fourier interpolation (x5, In_tet x10) → per-band images and `metrics.json` |
| `compare.py` | matches bands with HZDR and writes `comparison.csv`, `bands.csv`, `comparison.json` and `compare_<entry>.png` |

Inputs: MAIN-OPTICS (`OPT-LOPTICS`) for non-magnetic entries, using the spin-up
channel with x2 degeneracy. MAIN-RELAX (`DFT-SCF`, ISPIN=2) for HZDR's
spin-polarized entries (Fe, Co_hcp, Co_fcc, Ni).

Skipped, because JARVIS has no entry with the HZDR structure and raw files:
Mn (HZDR simple cubic), Cs (bcc), In_fcc.

## Files per entry

- `band<N>_<El>[_spinup|_spindown].png`: one Fermi-surface sheet. N is the
  VASP band index.
- `band<N>_..._velocity.png`: the same sheet colored by |v_F|.
- `all_<El>.png` and `all_<El>.html`: all sheets together (the HTML is interactive).
- `compare_<entry>.png`: HZDR images on the top row, JARVIS on the bottom row.
- `metrics.json`: the per-band and total metrics below.

## Metrics (per band and spin)

- **electrons / holes / occupied_fraction / fs_volume_A3**: from the dense
  interpolated full-BZ mesh. Summed over all bands, they reproduce NELECT to
  within about 0.05.
- **area_A2**: Fermi-surface area in Å⁻² (2π included).
- **n_occupied_regions / n_empty_regions, *_percolates**: topology on the
  periodic mesh. A region "percolates" if it connects to its own periodic image.
- **type**: electron or hole.
  - Rule 1 (topology): compact occupied pockets inside a percolating empty
    region give "electron"; the reverse gives "hole".
  - Rule 2: if both regions percolate (open surfaces), the sign of
    dArea/dE decides. This rule is less reliable.
- **dos_states_eV_cell**: N(E_F) from the surface integral ∫dS/(ħ|v|).
  `gamma_band` is the bare Sommerfeld coefficient, without electron-phonon
  enhancement.
- **plasma_eV**: intraband (Drude) plasma energy, isotropic average.
- **vF_mean / range**: in m/s and Hartree atomic units.
- **dhva**: extremal orbits for three field directions. Cubic metals use
  [100], [110], [111]. Hexagonal metals use [001], [100], [120]. Tetragonal
  metals use [001], [100], [110]. Each orbit has:
  - its area and frequency, F = ħA/(2πe) = 10.48 kT per Å⁻²;
  - the cyclotron mass m*/m_e = (ħ²/2πm_e) dA/dE. Electron orbits have
    m* > 0, hole orbits m* < 0.

  The orbits are found with a periodic cubic-spline E(k), plane slicing,
  contour tracing, extremum tracking along the field, and a zoomed re-trace
  for accuracy.

## Known caveats

- **Code version.** The results in this folder were produced with an earlier
  IFermi 0.3.8 + pymatgen version of `per_band_fermi.py`. The current script
  uses `fermisurf/core.py` instead. On 69 JARVIS metals the two agree: sheet
  areas to a median 3e-7 relative difference, DOS(E_F), plasma energy and
  v_F to ~1e-4, and identical electron counts, electron/hole types and dHvA
  orbits. Pocket-centre labels differ: the old code used a k-path frame
  rotated relative to the cell, so some pockets (e.g. Al's 12 K-point
  pockets) were labelled "general".
- **IFermi 0.3.8 Wigner–Seitz bug (old version only).** IFermi's Wigner–Seitz
  mode dropped whole sheets for some meshes (the Li, Na and K spheres), so
  the old metrics used the reciprocal-cell surface. Metrics always use the
  reciprocal cell; the new code's own Wigner–Seitz clipping is used for all
  pictures.
- **Band numbering.** HZDR and VASP count different core/semicore bands, so
  `compare.py` fits one offset per entry (`band_offset`).
- **β-Sn.** HZDR appears to use the 4-atom conventional cell (bands 25–31),
  while JARVIS uses the 2-atom primitive cell. The band counts differ by
  construction.
- **HZDR lattice data.** HZDR lists V and Cr as "fcc", but their lattice
  constants are bcc. Y, Os and Re show identical lattice constants on the site,
  which is probably a copy error.
- **Electron/hole labels.** For nearly full bands whose empty states form
  isolated pockets, HZDR usually says "electron" while topology says "hole".
  This looks like a convention difference, not a DFT disagreement.
- **dHvA validation.** The frequencies have only been spot-checked (Cu,
  against values recalled from memory). Compare them with tabulated
  experimental data before publishing.
