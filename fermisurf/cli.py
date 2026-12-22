"""Command-line interface: ``fermisurf <command> ...``.

fermisurf analyze vasprun.xml -o out/      per-band descriptors + images
fermisurf plot vasprun.xml -o fs.html      interactive Fermi surface
fermisurf slakonet --jid JVASP-816         SlakoNet tight-binding surface
"""

import argparse
import json
import sys

from fermisurf import __version__


def _analyze(argv):
    ap = argparse.ArgumentParser(
        prog="fermisurf analyze",
        description="Per-band Fermi surfaces and descriptors (FermiDB "
        "workflow) from a VASP vasprun.xml.",
    )
    ap.add_argument("vasprun", help="path to vasprun.xml")
    ap.add_argument("-o", "--out-dir", default=".", help="output folder")
    ap.add_argument("--label", default=None, help="name used in file names")
    ap.add_argument("--interpolation-factor", type=float, default=5.0)
    ap.add_argument(
        "--spin",
        choices=["both", "up"],
        default="both",
        help="up: spin-up channel only, degeneracy 2",
    )
    ap.add_argument(
        "--window",
        type=float,
        default=1.5,
        help="keep bands within this many eV of E_F",
    )
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--no-dhva", action="store_true")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args(argv)
    from fermisurf.analysis import analyze

    out = analyze(
        a.vasprun,
        out_dir=a.out_dir,
        label=a.label,
        interpolation_factor=a.interpolation_factor,
        spin=a.spin,
        window=a.window,
        plots=not a.no_plots,
        dhva_orbits=not a.no_dhva,
        verbose=not a.quiet,
    )
    if a.quiet:
        print(json.dumps(out["totals"]))


def _plot(argv):
    from fermisurf import vasp_fermi

    if argv and not argv[0].startswith("-"):
        argv = ["--vasprun", argv[0]] + argv[1:]
    argv = ["--out" if x == "-o" else x for x in argv]
    vasp_fermi.main(argv)


def _slakonet(argv):
    from fermisurf import slakonet_fermi

    slakonet_fermi.main(argv)


COMMANDS = {"analyze": _analyze, "plot": _plot, "slakonet": _slakonet}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    if argv[0] in ("-V", "--version"):
        print(f"fermisurf {__version__}")
        return 0
    if argv[0] not in COMMANDS:
        print(f"unknown command {argv[0]!r}; choose from {sorted(COMMANDS)}")
        return 2
    COMMANDS[argv[0]](argv[1:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
