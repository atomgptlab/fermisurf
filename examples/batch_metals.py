"""Batch Fermi surfaces from the repository root.

python examples/batch_metals.py --metals Li Al Mn
python examples/batch_metals.py --batch second --route vasp --xml-dir data
python examples/batch_metals.py --help
"""

import argparse
import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

# December 7 Colab batches. Cs was disabled in the notebook.
FIRST = dict(
    Li=14616,
    Be=834,
    Na=14608,
    Mg=919,
    Al=816,
    K=14800,
    Ca=14729,
    Sc=14810,
    Ti=14732,
    V=1041,
    Cr=861,
    Mn=922,
    Fe=14619,
)
SECOND = dict(
    Co=858,
    Ni=943,
    Cu=867,
    Zn=1056,
    Rb=21207,
    Sr=21208,
    Y=1050,
    Zr=14612,
    Nb=934,
    Mo=925,
    Tc=1020,
    Ru=987,
    Rh=984,
    Pd=963,
    Ag=813,
    Cd=849,
    In=898,
    Sn=14823,
    Ba=14604,
    La=910,
    Hf=802,
    Ta=1014,
    W=1044,
    Re=981,
    Os=952,
    Ir=901,
    Pt=972,
    Au=825,
    Hg=25273,
    Tl=14822,
    Pb=961,
)
METALS = FIRST | SECOND


def log(folder, metal, route, value, status):
    with (folder / "generation_log.csv").open("a", newline="") as stream:
        writer = csv.writer(stream)
        if not stream.tell():
            writer.writerow(["Metal", "Route", "Parameter", "Status"])
        writer.writerow([metal, route, value, status])
    print(metal, route, value, status, flush=True)


def generate(options, metal, route):
    folder = options.output_dir
    if route == "VASP":
        xml = options.xml_dir / f"{metal}_vasprun.xml"
        target = folder / f"{metal}_vasp_fermi.html"
        args = [
            "fermisurf.vasp_fermi",
            "--vasprun",
            str(xml),
            "--interpolation-factor",
        ]
        values = [5, 2]
    else:
        target = folder / f"{metal}_fermi.html"
        args = [
            "fermisurf.slakonet_fermi",
            "--jid",
            f"JVASP-{METALS[metal]}",
            "--nk",
        ]
        values = options.nk or ([20, 10] if metal in FIRST else [20, 10, 5])

    if target.is_file() and target.stat().st_size:
        print("Already generated", target)
        return True
    if route == "VASP" and not xml.is_file():
        log(folder, metal, route, "", "Missing XML")
        return False

    for value in values:
        # Publish only complete files, so interrupted runs can resume.
        with TemporaryDirectory(dir=folder) as temp:
            path = Path(temp) / target.name
            cmd = [sys.executable, "-m", *args, str(value), "--out", str(path)]
            print("Running", *cmd, flush=True)
            try:
                result = subprocess.run(cmd, timeout=options.timeout)
            except subprocess.TimeoutExpired:
                log(folder, metal, route, value, "Timeout")
                continue
            if (
                result.returncode == 0
                and path.is_file()
                and path.stat().st_size
            ):
                path.replace(target)
                log(folder, metal, route, value, "Success")
                return True
            log(folder, metal, route, value, "Failed")
    return False


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--batch",
        choices=["first", "second", "all"],
        default="all",
        help="first = Li through Fe, second = Co through Pb, default both",
    )
    group.add_argument("--metals", nargs="+", choices=METALS, metavar="SYMBOL")
    parser.add_argument(
        "--route", choices=["both", "slakonet", "vasp"], default="both"
    )
    parser.add_argument(
        "--nk", nargs="+", type=int, help="Override SlaKoNet retry sequence"
    )
    parser.add_argument(
        "--timeout", type=int, default=1800, help="Seconds per attempt"
    )
    parser.add_argument(
        "--xml-dir",
        type=Path,
        default=Path("."),
        help="Directory with files such as Al_vasprun.xml",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("fermi_collection")
    )
    options = parser.parse_args(argv)
    if options.timeout <= 0 or (options.nk and min(options.nk) <= 0):
        parser.error("timeout and nk must be positive")
    metals = (
        options.metals
        or {"first": FIRST, "second": SECOND, "all": METALS}[options.batch]
    )
    routes = {
        "both": ["SlaKoNet", "VASP"],
        "slakonet": ["SlaKoNet"],
        "vasp": ["VASP"],
    }
    counts = dict.fromkeys(routes[options.route], 0)
    options.output_dir.mkdir(parents=True, exist_ok=True)
    for index, metal in enumerate(metals, 1):
        print(
            f"[{index}/{len(metals)}] {metal} JVASP-{METALS[metal]}",
            flush=True,
        )
        for route in counts:
            counts[route] += generate(options, metal, route)
    for route, count in counts.items():
        print(f"{route} HTML files: {count}/{len(metals)}")
    print("Output directory", options.output_dir.resolve())
    return int(any(count < len(metals) for count in counts.values()))


if __name__ == "__main__":
    sys.exit(main())
