# fermisurf

First-principles Fermi surfaces and Fermi-surface descriptors from VASP
calculations (or SlakoNet tight-binding models). `fermisurf` is the code
behind **FermisurfDB**, a database of Fermi surfaces for about 40,000 metals
from the JARVIS-DFT database [1-3], which can be explored at
[atomgpt.org/fermisurf](https://atomgpt.org/fermisurf). The Fermi-surface
app is part of [AtomGPT.org](https://atomgpt.org), an open-access platform
that hosts web apps, machine-learning models and AI agents for materials
design [4, 5]. The paper describing the code, the database and the
machine-learning models is available as a preprint:
[arXiv:2612.45395](https://arxiv.org/abs/2612.45395).

![FermisurfDB Fermi surfaces](https://raw.githubusercontent.com/atomgptlab/fermisurf/main/docs/fermidb_gallery.png)

*Fermi surfaces from FermisurfDB, computed with `fermisurf`: (a) elemental
metals, (b) separate band sheets of Al and Pb, (c) candidate topological
metals (spin-orbit spillage > 0.2) and (d) superconductor candidates
(predicted Tc > 20 K), labelled by the topology class of their most connected
sheet (pocket, tube, slab or network). Each sheet is light on the side facing
empty states and dark on the occupied side.*

For a VASP `vasprun.xml`, or simply a JARVIS-DFT ID, it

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

## Install

```bash
pip install fermisurf              # core: numpy scipy scikit-image spglib ase BoltzTraP2 matplotlib
pip install "fermisurf[all]"       # + plotly (HTML views) and jarvis-tools (JARVIS IDs, k-point labels)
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

## Quick start: Fermi surface from a JARVIS ID

Give a JARVIS-DFT ID; `fermisurf` downloads the `vasprun.xml` of its
calculation from the JARVIS-DFT [1-3] figshare archive and computes everything
(needs `pip install "fermisurf[all]"`):

```bash
fermisurf jarvis JVASP-816 -o Al/
```

```
JVASP-816: Al/JVASP-816_OPT-LOPTICS_vasprun.xml
band 2: hole (topology) e=0.9770 area=24.878 ... N=0.3181/eV vF=0.758au dHvA={'[100]': 1, '[110]': 2, '[111]': 2}
band 3: electron (topology) e=0.0249 area=4.750 ... N=0.0995/eV vF=0.496au dHvA={'[100]': 1, '[110]': 3, '[111]': 3}
totals {"dos_EF_states_eV_atom": 0.4177, "gamma_band_mJ_mol_K2": 0.984, "plasma_eV": 12.19, ...}
```

The folder `Al/` then contains `metrics.json` (all descriptors, below), an
image of every Fermi sheet, colored by band and by Fermi velocity, a
combined image of all sheets, and an interactive HTML view
(`all_JVASP-816.html`):

![Al Fermi surface from fermisurf jarvis JVASP-816](https://raw.githubusercontent.com/atomgptlab/fermisurf/main/docs/al_JVASP-816.png)

The same in Python:

```python
from fermisurf import analyze
from fermisurf.jarvis import fetch_vasprun

xml = fetch_vasprun("JVASP-816", "Al")       # Al, linear-optics run
m = analyze(xml, out_dir="Al", label="Al")
print(m["totals"])          # N(E_F), gamma_band, plasma energy, electron count
for b in m["bands"]:        # one entry per Fermi sheet
    print(b["band"], b["type"], b["area_A2"], b["vF_mean_ms"])
    print(b["dhva"]["[100]"])   # [{"F_T": 64607, "mstar": -1.61, ...}, ...]
```

The optics run (OPT-LOPTICS) is used when available, else the
self-consistent run (`--source DFT-SCF`). Raw files are published for a
large part, but not all, of JARVIS-DFT.

## Your own VASP calculation

```bash
fermisurf analyze vasprun.xml -o out/       # metrics.json + per-band PNGs + HTML
fermisurf analyze vasprun.xml -o out/ --no-plots --no-dhva   # descriptors only, fast
fermisurf plot vasprun.xml -o fs.html       # interactive Fermi surface only
```

`vasprun.xml` may be gzip-compressed. Any self-consistent or static run
works; the irreducible k-points are enough, because the bands are
Fourier-interpolated. By default (`--spin auto`) a spin-polarized run is
treated channel by channel and a non-magnetic one with a single channel.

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

## SlakoNet tight-binding route

```bash
fermisurf slakonet --poscar POSCAR --nk 24 --out fs.html
fermisurf slakonet --jid JVASP-1002 --nk 24 --out fs.html
```

`--nk` sets the Monkhorst-Pack grid per axis (20-30 is a good range),
`--model PATH` selects a SlakoNet model, and `--device cuda` uses a GPU.

The SlakoNet route needs no DFT calculation: it samples the bands of a
Slater-Koster tight-binding model on a full grid, so it is fast but less
accurate than the VASP route.

## Repository

| Path | Content |
|---|---|
| `fermisurf/core.py` | vasprun parser, BoltzTraP2 interpolation, Wigner-Seitz clipping, high-symmetry points, PNG/HTML plotting |
| `fermisurf/analysis.py` | per-band descriptors, electron/hole rule, dHvA orbits, topology (the FermisurfDB workflow) |
| `fermisurf/jarvis.py` | download JARVIS-DFT calculations by ID |
| `fermisurf/cli.py` | `fermisurf` command |
| `fermisurf/vasp_fermi.py`, `fermisurf/isosurface.py`, `fermisurf/slakonet_fermi.py` | interactive plots; SlakoNet route |
| `examples/`, `docs/` | notebooks, a batch script, README images |
| `jarvis_hzdr/` | benchmark of the elemental metals against the HZDR Fermi Surface Explorer and experiment |
| `tests/` | regression tests on Na and Al |

## Citation

If you use `fermisurf` or FermisurfDB, please cite:

S. Kwon and K. Choudhary, Fermisurf: A Large-Scale First-Principles
Database, Open-Source Tools, and Machine-Learning Models for Fermi Surfaces,
*arXiv*:2612.45395 (2026).
[arXiv:2612.45395](https://arxiv.org/abs/2612.45395)

and, for JARVIS-DFT and AtomGPT.org, the references below.

## References

1. K. Choudhary et al., The joint automated repository for various integrated
   simulations (JARVIS) for data-driven materials design,
   *npj Comput. Mater.* **6**, 173 (2020).
   [doi:10.1038/s41524-020-00440-1](https://doi.org/10.1038/s41524-020-00440-1)
2. K. Choudhary et al., Computational screening of high-performance
   optoelectronic materials using OptB88vdW and TB-mBJ formalisms,
   *Sci. Data* **5**, 180082 (2018).
   [doi:10.1038/sdata.2018.82](https://doi.org/10.1038/sdata.2018.82)
3. K. Choudhary, The JARVIS infrastructure is all you need for materials
   design, *Comput. Mater. Sci.* **259**, 114063 (2025).
   [doi:10.1016/j.commatsci.2025.114063](https://doi.org/10.1016/j.commatsci.2025.114063)
4. J. Lee, J. Ely, K. Zhang, A. Ajith, C. R. Campbell and K. Choudhary,
   AGAPI-Agents: An Open-Access Agentic AI Platform for Accelerated
   Materials Design on AtomGPT.org, *J. Phys. Chem. Lett.* **17**,
   7221-7231 (2026).
   [doi:10.1021/acs.jpclett.6c00837](https://doi.org/10.1021/acs.jpclett.6c00837)
5. K. Choudhary, Domain Tools Make the Agent: Design Principles for
   Scientific Tool Ecosystems from the AtomGPT.org Super App Store,
   *ChemRxiv* (2026).
   [doi:10.26434/chemrxiv.15014357/v2](https://doi.org/10.26434/chemrxiv.15014357/v2)

## License

Apache-2.0
