"""Download JARVIS vasprun.xml for each HZDR entry and run per_band_fermi.py.

    python run_all.py [--workers 4] [--only Al Cu]

Inputs : jid_map.json (from match_jids.py)
Data   : ../jarvis_vasp/<folder>/<set>/{vasprun.xml,INCAR,KPOINTS,POSCAR}
Output : ../jarvis_fermisurf/<folder>/  (images, all_*.html, metrics.json,
         run.log)
Non-magnetic HZDR entries use MAIN-OPTICS (OPT-LOPTICS) with --spin up;
spin-polarized HZDR entries use MAIN-RELAX (DFT-SCF) with both spins.
"""

import argparse
import io
import json
import subprocess
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from jarvis.db.figshare import data

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VASP = ROOT / "jarvis_vasp"
OUT = ROOT / "jarvis_fermisurf"
KEEP = ("vasprun.xml", "INCAR", "KPOINTS", "POSCAR")
SKIP = {"Mn", "Cs", "In_fcc"}  # no JARVIS entry with the HZDR structure


def fetch(url_by_set, jid, folder, kind):
    d = VASP / folder / kind
    if (d / "vasprun.xml").is_file():
        return d / "vasprun.xml"
    d.mkdir(parents=True, exist_ok=True)
    url = url_by_set[kind][jid]
    with urllib.request.urlopen(url, timeout=600) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    for name in z.namelist():
        base = Path(name).name
        if base in KEEP:
            (d / base).write_bytes(z.read(name))
    return d / "vasprun.xml"


def run_one(rec, urls, args):
    folder, choice = rec["folder"], rec["choice"]
    out = OUT / folder
    if (out / "metrics.json").is_file() and not args.force:
        return folder, "done already"
    out.mkdir(parents=True, exist_ok=True)
    kind = "DFT-SCF" if rec["spin_polarized"] else "OPT-LOPTICS"
    try:
        xml = fetch(urls, choice["jid"], folder, kind)
    except Exception as e:  # noqa: BLE001
        return folder, f"download failed: {e}"
    cmd = [
        sys.executable,
        "-W",
        "ignore",
        str(HERE / "per_band_fermi.py"),
        "--vasprun",
        str(xml),
        "--element",
        rec["element"],
        "--out-dir",
        str(out),
        "--spin",
        "both" if rec["spin_polarized"] else "up",
    ]
    with open(out / "run.log", "w") as log:
        log.write(" ".join(cmd) + "\n")
        log.flush()
        r = subprocess.run(
            cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout
        )
    m = out / "metrics.json"
    if r.returncode == 0 and m.is_file():
        d = json.loads(m.read_text())
        d["jid"], d["source_set"] = choice["jid"], kind
        m.write_text(json.dumps(d, indent=2))
        return folder, "ok"
    return folder, f"failed rc={r.returncode} (see run.log)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--timeout", type=int, default=4 * 3600)
    ap.add_argument("--store", default=str(VASP))
    args = ap.parse_args()
    VASP.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    raw = data("raw_files", store_dir=args.store)
    urls = {
        k: {i["name"][:-4]: i["download_url"] for i in raw[k]}
        for k in ("OPT-LOPTICS", "DFT-SCF")
    }
    recs = [
        r
        for r in json.loads((HERE / "jid_map.json").read_text())
        if r["folder"] not in SKIP and r["choice"]
    ]
    if args.only:
        recs = [r for r in recs if r["folder"] in args.only]
    print(f"{len(recs)} entries, {args.workers} workers", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        for folder, status in ex.map(lambda r: run_one(r, urls, args), recs):
            print(f"{folder}: {status}", flush=True)


if __name__ == "__main__":
    main()
