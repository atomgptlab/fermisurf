"""Backward-compatible wrapper around ``fermisurf analyze``.

    python per_band_fermi.py --vasprun vasprun.xml --element Al --out-dir Al

The analysis code now lives in the package (fermisurf/analysis.py); this
script keeps the command line used to build FermisurfDB working.
"""

import argparse
from pathlib import Path

try:
    from fermisurf.analysis import analyze
except ImportError:  # run from a source checkout without installing
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from fermisurf.analysis import analyze  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vasprun", required=True)
    ap.add_argument("--element", default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    ap.add_argument("--interpolation-factor", type=float, default=5)
    ap.add_argument("--spin", choices=["both", "up"], default="both")
    ap.add_argument("--window", type=float, default=1.5)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--no-dhva", action="store_true")
    a = ap.parse_args()
    analyze(
        a.vasprun,
        out_dir=a.out_dir,
        label=a.element,
        interpolation_factor=a.interpolation_factor,
        spin=a.spin,
        window=a.window,
        plots=not a.no_plots,
        dhva_orbits=not a.no_dhva,
        verbose=True,
    )


if __name__ == "__main__":
    main()
