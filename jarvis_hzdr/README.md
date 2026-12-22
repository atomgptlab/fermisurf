# JARVIS-DFT Fermi surfaces vs. the HZDR Fermi Surface Explorer

Per-band and total Fermi surfaces, with quantitative metrics, for 43 elemental
metals. They are computed from JARVIS-DFT VASP calculations and compared with the
KKR Fermi surfaces of the HZDR Fermi Surface Explorer
(https://www.hzdr.de/projects/fermisur/).

## Contents

- `results/<Element>/`
  - `band<N>_<El>.png` and `band<N>_<El>_velocity.png`: per-band sheets.
  - `all_<El>.png` and `all_<El>.html`: the total Fermi surface; the HTML is an
    interactive plotly view.
  - `metrics.json`: per-band electron/hole type, electron count, area, topology,
    DOS(E_F), Fermi velocities, dHvA frequencies and cyclotron masses, plus totals
    (gamma_band, plasma energy).
- `results/comparison.{csv,json}`: one row per element compared with HZDR.
- `results/bands.csv`: one row per band.
- `results/README.md`: method details and caveats.
- `scripts/`
  - `scrape_hzdr.py`: rebuilds the local HZDR image mirror (`hzdr_fermisurf/`).
  - `match_jids.py`: picks a JARVIS ID for each HZDR element and writes
    `jid_map.json`.
  - `run_all.py`: downloads the JARVIS raw VASP files and runs
    `per_band_fermi.py` (BoltzTraP2 interpolation + `fermisurf/core.py`) for
    every element.
  - `compare.py`: matches bands to HZDR and writes the comparison tables.

HZDR images are not redistributed (CC BY-NC-ND 4.0). Run `scrape_hzdr.py` to
fetch them locally; `compare.py` then also builds side-by-side
`compare_<El>.png` sheets.

## Reproducing

The scripts expect sibling folders next to the directory that holds them:

```
<root>/
  <scripts dir>/      # this repo's scripts/
  hzdr_fermisurf/     # python scrape_hzdr.py
  jarvis_vasp/        # filled by run_all.py
  jarvis_fermisurf/   # output of run_all.py (this repo's results/)
```

Requirements: BoltzTraP2, ase, jarvis-tools, scipy, scikit-image, spglib,
matplotlib, plotly (`pip install "fermisurf[all]"`). IFermi and pymatgen are no
longer needed.
Peak memory is about 4–6 GB per element with `--window 1.5`.
