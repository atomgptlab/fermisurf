"""Command-line interface: ``fermisurf <command> ...``.

fermisurf jarvis JVASP-816 -o Al/          download a JARVIS-DFT run + analyze
fermisurf analyze vasprun.xml -o out/      per-band descriptors + images
fermisurf plot vasprun.xml -o fs.html      interactive Fermi surface
fermisurf slakonet --jid JVASP-816         SlakoNet tight-binding surface
"""

import argparse
import json
import sys

from fermisurf import __version__


def _options(ap):
    ap.add_argument("-o", "--out-dir", default=".", help="output folder")
    ap.add_argument("--label", default=None, help="name used in file names")
    ap.add_argument("--interpolation-factor", type=float, default=5.0)
    ap.add_argument(
        "--spin",
        choices=["auto", "both", "up"],
        default="auto",
        help="auto: one channel unless the run is spin-polarized",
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


def _run(a, vasprun):
    from fermisurf.analysis import analyze

    out = analyze(
        vasprun,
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
    return out


def _analyze(argv):
    ap = argparse.ArgumentParser(
        prog="fermisurf analyze",
        description="Per-band Fermi surfaces and descriptors (FermisurfDB "
        "workflow) from a VASP vasprun.xml.",
    )
    ap.add_argument("vasprun", help="path to vasprun.xml (or .xml.gz)")
    _options(ap)
    a = ap.parse_args(argv)
    _run(a, a.vasprun)


def _jarvis(argv):
    ap = argparse.ArgumentParser(
        prog="fermisurf jarvis",
        description="Download the vasprun.xml of a JARVIS-DFT calculation "
        "and compute its Fermi surfaces and descriptors.",
    )
    ap.add_argument("jid", help="JARVIS ID, e.g. JVASP-816")
    _options(ap)
    ap.add_argument(
        "--source",
        choices=["OPT-LOPTICS", "DFT-SCF"],
        default=None,
        help="calculation to use (default: optics run, else SCF run)",
    )
    ap.add_argument(
        "--store-dir",
        default=None,
        help="folder for the jarvis-tools raw-file index",
    )
    a = ap.parse_args(argv)
    from fermisurf.jarvis import SOURCES, fetch_vasprun

    sources = (a.source,) if a.source else SOURCES
    xml = fetch_vasprun(a.jid, a.out_dir, sources, a.store_dir)
    if not a.quiet:
        print(f"{a.jid}: {xml}")
    if a.label is None:
        a.label = a.jid
    _run(a, xml)


def _plot(argv):
    from fermisurf import vasp_fermi

    if argv and not argv[0].startswith("-"):
        argv = ["--vasprun", argv[0]] + argv[1:]
    argv = ["--out" if x == "-o" else x for x in argv]
    vasp_fermi.main(argv)


def _slakonet(argv):
    from fermisurf import slakonet_fermi

    slakonet_fermi.main(argv)


COMMANDS = {
    "jarvis": _jarvis,
    "analyze": _analyze,
    "plot": _plot,
    "slakonet": _slakonet,
}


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
