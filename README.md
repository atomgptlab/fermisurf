# fermisurf

First-principles Fermi surfaces and Fermi-surface descriptors from VASP
calculations (or SlakoNet tight-binding models). `fermisurf` is the code
behind **FermiDB**, a database of Fermi surfaces for about 40,000 metals
from JARVIS-DFT, which can be explored at
[atomgpt.org/fermisurf](https://atomgpt.org/fermisurf).

For a `vasprun.xml` it

- Fourier-interpolates the bands near the Fermi level with
  [BoltzTraP2](https://gitlab.com/sousaw/BoltzTraP2),
- extracts every Fermi sheet (marching cubes) and clips it to the first
  Brillouin zone (Wigner-Seitz cell),
- computes the density of states at E_F, the bare Sommerfeld coefficient,
  the plasma-frequency tensor and plasma energy, and the Fermi velocity,
- labels each sheet electron- or hole-like,
- finds de Haas-van Alphen (dHvA) extremal orbits with band masses for three
  field directions,
- classifies the topology of each sheet (pocket, tube, slab, network; genus;
  pocket centers at labelled high-symmetry points),
- writes per-band images and an interactive HTML view.

No IFermi or pymatgen is needed.

## Install

```bash
pip install fermisurf              # core: numpy scipy scikit-image spglib ase BoltzTraP2 matplotlib
pip install "fermisurf[all]"       # + plotly (HTML views) and jarvis-tools (k-point labels)
pip install "fermisurf[slakonet]"  # + SlakoNet tight-binding route (torch)
```

BoltzTraP2 contains a C extension. If `pip` cannot build it on your system,
install it from conda-forge first (`conda install -c conda-forge boltztrap2`).

From source:

```bash
git clone https://github.com/atomgptlab/fermisurf
cd fermisurf
pip install -e ".[all,test]"
pytest
```

## Quick start

Command line:

```bash
fermisurf analyze vasprun.xml -o Al/        # metrics.json + per-band PNGs + HTML
fermisurf analyze vasprun.xml -o Al/ --no-plots --no-dhva   # descriptors only, fast
fermisurf plot vasprun.xml -o fs.html       # interactive Fermi surface
fermisurf slakonet --jid JVASP-816 --nk 24 --out Al_fermi.html
```

Python:

```python
from fermisurf import analyze

m = analyze("vasprun.xml", out_dir="Al", label="Al")
print(m["totals"])          # N(E_F), gamma_band, plasma energy, electron count
for b in m["bands"]:        # one entry per Fermi sheet
    print(b["band"], b["type"], b["area_A2"], b["vF_mean_ms"])
    print(b["dhva"])        # {"[100]": [{"F_T": ..., "mstar": ...}, ...], ...}
```

`vasprun.xml` may be gzip-compressed. Any self-consistent or static run works;
the irreducible k-points are enough, because the bands are
Fourier-interpolated. Spin-polarized runs are treated channel by channel
(`spin="both"`); use `spin="up"` for an `ISPIN=2` run of a non-magnetic metal.

### Lower-level API

```python
from fermisurf import core as fc

cell, kpts, eig, ef, info = fc.read_vasprun("vasprun.xml")
lo, eig = fc.trim_bands(eig, ef, 1.5)          # bands within 1.5 eV of E_F
grids, vels = fc.interpolate(cell, kpts, eig, factor=5)
ws = fc.WignerSeitz(cell.reciprocal)
tri, vnorm = fc.ws_isosurface(grids[0][0], ef, cell.reciprocal, ws, vels[0][0])
```

## Output (`metrics.json`)

| Field | Unit | Description |
|---|---|---|
| `formula`, `spacegroup`, `natoms`, `nelect`, `efermi_eV` | | run information |
| `interpolation_factor`, `mesh` | | interpolation settings and grid |
| `totals.dos_EF_states_eV_atom` | states/eV/atom | N(E_F) |
| `totals.gamma_band_mJ_mol_K2` | mJ/mol/K² | bare Sommerfeld coefficient |
| `totals.plasma_eV` | eV | isotropic plasma energy |
| `bands[].type`, `bands[].type_rule` | | electron or hole, and the rule used |
| `bands[].area_A2`, `bands[].dArea_dE_A2_per_eV` | Å⁻², Å⁻²/eV | sheet area and its energy derivative |
| `bands[].dos_states_eV_cell`, `bands[].plasma_eV` | | sheet contributions |
| `bands[].vF_mean_ms`, `bands[].vF_range_ms` | m/s | Fermi velocity |
| `bands[].topology` | | occupied/empty components: wrap rank, genus, center |
| `bands[].dhva` | T, m_e | extremal orbits per field direction |
| `code_version` | | version that produced the file |

## SlakoNet route

```bash
fermisurf slakonet --poscar POSCAR --nk 24 --out fs.html
fermisurf slakonet --jid JVASP-1002 --nk 24 --out fs.html
```

`--nk` sets the Monkhorst-Pack grid per axis (20-30 is a good range),
`--model PATH` selects a SlakoNet model, and `--device cuda` uses a GPU.

![Aluminum Fermi surface](examples/Al_fermi_check.png)

## Repository

| Path | Content |
|---|---|
| `fermisurf/core.py` | vasprun parser, BoltzTraP2 interpolation, Wigner-Seitz clipping, high-symmetry points, PNG/HTML plotting |
| `fermisurf/analysis.py` | per-band descriptors, electron/hole rule, dHvA orbits, topology (the FermiDB workflow) |
| `fermisurf/cli.py` | `fermisurf` command |
| `fermisurf/vasp_fermi.py`, `fermisurf/isosurface.py`, `fermisurf/slakonet_fermi.py` | interactive plots; SlakoNet route |
| `examples/` | notebooks and a batch script |
| `jarvis_hzdr/` | benchmark of the elemental metals against the HZDR Fermi Surface Explorer and experiment |
| `tests/` | regression tests on Na and Al |

## Citation

If you use `fermisurf` or FermiDB, please cite:

S. Kwon and K. Choudhary, *FermiDB: A Large-Scale Database of
First-Principles Fermi Surfaces Benchmarked Against Experiment* (2026).

## License

Apache-2.0
