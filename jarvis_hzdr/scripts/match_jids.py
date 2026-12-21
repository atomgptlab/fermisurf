"""Pick a JARVIS-DFT JID for every HZDR Fermi-surface entry.

Candidates: single-element dft_3d entries with a MAIN-OPTICS (OPT-LOPTICS)
raw archive (and MAIN-RELAX = DFT-SCF for HZDR spin-polarized entries) whose
space group matches the HZDR structure; ties broken by closest conventional
lattice constant a, then lowest formation energy.

Writes jid_map.json next to this script.
"""

import json
import sys
from pathlib import Path

import numpy as np
import spglib
from jarvis.db.figshare import data

HERE = Path(__file__).resolve().parent
HZDR = HERE.parent / "hzdr_fermisurf" / "index.json"
STORE = sys.argv[1] if len(sys.argv) > 1 else "."
BOHR = 0.529177210903

# HZDR structure label -> allowed space groups
SG = {
    "fcc": [225],
    "bcc": [229],
    "hcp": [194],
    "scu": [221],
    "A6": [139],  # In (body-centred tetragonal)
    "A5": [141],  # beta-Sn
}
# atoms in the primitive cell of each HZDR structure
NATOMS = {"fcc": 1, "bcc": 1, "scu": 1, "hcp": 2, "A6": 1, "A5": 2}
# HZDR labels V and Cr "fcc" but the lattice constants are those of bcc
FIX = {"V": "bcc", "Cr": "bcc"}


def parse_lat(s):
    out = {}
    for part in s.replace(",", " ").split():
        if "=" in part:
            k, v = part.split("=")
            out[k] = float(v) * BOHR
    return out


def main():
    hz = json.load(open(HZDR))
    raw = data("raw_files", store_dir=STORE)
    have = {
        k: {i["name"][:-4] for i in raw[k]} for k in ("OPT-LOPTICS", "DFT-SCF")
    }
    dft = data("dft_3d", store_dir=STORE)
    elem = {}
    for e in dft:
        els = set(e["atoms"]["elements"])
        if len(els) == 1:
            elem.setdefault(els.pop(), []).append(e)

    out = []
    for h in hz:
        sym, folder = h["element"], h["folder"]
        label = FIX.get(sym, h["crystal_structure"].split()[0])
        lat = parse_lat(h["crystal_structure"])
        need = ["OPT-LOPTICS"] + (["DFT-SCF"] if h["spin_polarized"] else [])
        cands = []
        for e in elem.get(sym, []):
            jid = e["jid"]
            if not all(jid in have[k] for k in need):
                continue
            at = e["atoms"]
            lm = np.array(at["lattice_mat"], dtype=float)
            pos = np.array(at["coords"], dtype=float)
            if at.get("cartesian"):
                pos = pos @ np.linalg.inv(lm)
            kinds = sorted(set(at["elements"]))
            zs = [kinds.index(x) + 1 for x in at["elements"]]
            ds = spglib.get_symmetry_dataset((lm, pos, zs), symprec=0.1)
            conv = np.linalg.norm(np.asarray(ds.std_lattice), axis=1)
            cands.append(
                dict(
                    jid=jid,
                    sg=int(ds.number),
                    a=float(conv[0]),
                    c=float(conv[2]),
                    natoms=len(at["elements"]),
                    ef=e.get("formation_energy_peratom"),
                    optb88vdw_bandgap=e.get("optb88vdw_bandgap"),
                    magmom=e.get("magmom_oszicar"),
                )
            )
        note = ""
        ok = [c for c in cands if c["sg"] in SG.get(label, [])]
        prim = [c for c in ok if c["natoms"] == NATOMS.get(label)]
        if prim:
            ok = prim
        elif ok:
            note = "no primitive-cell entry; using a larger cell"
        if not ok:
            ok, note = cands, f"no JARVIS entry with HZDR structure {label}"
        ok.sort(
            key=lambda c: (
                abs(c["a"] - lat.get("a", c["a"])),
                c["ef"] if isinstance(c["ef"], float) else 9,
            )
        )
        best = ok[0] if ok else None
        rec = dict(
            folder=folder,
            element=sym,
            hzdr_structure=label,
            hzdr_a_A=lat.get("a"),
            hzdr_c_A=lat.get("c"),
            spin_polarized=h["spin_polarized"],
            note=note,
            choice=best,
            n_candidates=len(cands),
        )
        out.append(rec)
        b = best or {}
        print(
            f"{folder:7s} {label:4s} -> {b.get('jid')} sg={b.get('sg')} "
            f"a={b.get('a', 0):.3f} (HZDR {lat.get('a', 0):.3f}) {note}",
            flush=True,
        )
    (HERE / "jid_map.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
