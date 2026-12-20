"""Compare JARVIS-DFT Fermi surfaces (jarvis_fermisurf/) with HZDR.

    python compare.py

Band numbering: HZDR and VASP count different core/semicore bands, so a
per-element offset (HZDR band = VASP band + offset) is chosen to maximize
the number of matching crossing bands (ties: smallest |offset|).

Writes ../jarvis_fermisurf/
    comparison.json      everything per entry and per band
    comparison.csv       one row per HZDR entry
    bands.csv            one row per matched / unmatched band
    <folder>/compare_<folder>.png   HZDR (top) vs JARVIS (bottom) images
"""

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HZ = ROOT / "hzdr_fermisurf"
JV = ROOT / "jarvis_fermisurf"
TILE = 260


def vf_range(s):
    try:
        lo, hi = [float(x) for x in s.split("-")]
        return lo, hi
    except Exception:  # noqa: BLE001
        return None


def key(b):
    return (b["band"], b.get("spin"))


def best_offset(hz_bands, jv_bands):
    best = (-1, 0)
    for off in range(-40, 41):
        jset = {(b["band"] + off, b.get("spin")) for b in jv_bands}
        n = sum(key(b) in jset for b in hz_bands)
        if n > best[0] or (n == best[0] and abs(off) < abs(best[1])):
            best = (n, off)
    return best[1]


def tile(path, label):
    img = Image.new("RGB", (TILE, TILE + 22), "white")
    if path and Path(path).is_file():
        im = Image.open(path).convert("RGB")
        im.thumbnail((TILE, TILE))
        img.paste(im, ((TILE - im.width) // 2, 22 + (TILE - im.height) // 2))
    else:
        ImageDraw.Draw(img).text(
            (TILE // 2 - 30, TILE // 2), "(none)", fill="gray"
        )
    ImageDraw.Draw(img).text((4, 4), label, fill="black")
    return img


def montage(folder, sym, pairs, out):
    cols = max(1, len(pairs))
    sheet = Image.new("RGB", (cols * TILE, 2 * (TILE + 22) + 24), "white")
    d = ImageDraw.Draw(sheet)
    d.text(
        (4, 4), f"{folder}: HZDR (top) vs JARVIS-DFT (bottom)", fill="black"
    )
    for i, p in enumerate(pairs):
        sp = f" {p['spin']}" if p["spin"] else ""
        h = p.get("hzdr")
        j = p.get("jarvis")
        hl = (
            f"HZDR band {h['band']}{sp} {h.get('type', '')}"
            if h
            else "HZDR: no band"
        )
        jl = (
            f"JARVIS band {j['band']}{sp} {j['type']}"
            if j
            else "JARVIS: no band"
        )
        hp = HZ / folder / h["images"]["fermi_surface"] if h else None
        jp = None
        if j:
            sfx = f"_spin{j['spin']}" if j.get("spin") else ""
            jp = JV / folder / f"band{j['band']}_{sym}{sfx}.png"
        sheet.paste(tile(hp, hl), (i * TILE, 24))
        sheet.paste(tile(jp, jl), (i * TILE, 24 + TILE + 22))
    sheet.save(out)


def main():
    jmap = {
        r["folder"]: r for r in json.loads((HERE / "jid_map.json").read_text())
    }
    rows, brows, full = [], [], []
    for hz in json.loads((HZ / "index.json").read_text()):
        folder, sym = hz["folder"], hz["element"]
        m = JV / folder / "metrics.json"
        jm = jmap.get(folder, {})
        ch = jm.get("choice") or {}
        if not m.is_file():
            rows.append(
                dict(
                    folder=folder,
                    status="not computed",
                    note=jm.get("note", ""),
                )
            )
            continue
        met = json.loads(m.read_text())
        jb = met["bands"]
        hb = hz["bands"]
        off = best_offset(hb, jb)
        jidx = {(b["band"] + off, b.get("spin")): b for b in jb}
        hidx = {key(b): b for b in hb}
        pairs = []
        for k in sorted(
            set(jidx) | set(hidx), key=lambda x: (str(x[1]), x[0])
        ):
            h, j = hidx.get(k), jidx.get(k)
            p = {
                "hzdr_band": k[0] if h else None,
                "jarvis_band": j["band"] if j else None,
                "spin": k[1],
                "hzdr": h,
                "jarvis": j,
            }
            if h and j:
                p["type_match"] = h.get("type") == j["type"]
                r = vf_range(h.get("fermi_velocity_range_au", ""))
                if r:
                    p["hzdr_vF_range"] = r
                    p["jarvis_vF_range_hartree_au"] = j["vF_range_au"]
            pairs.append(p)
            brows.append(
                dict(
                    folder=folder,
                    spin=k[1] or "",
                    hzdr_band=p["hzdr_band"] or "",
                    jarvis_band=p["jarvis_band"] or "",
                    status=(
                        "matched"
                        if h and j
                        else ("HZDR only" if h else "JARVIS only")
                    ),
                    hzdr_type=h.get("type", "") if h else "",
                    jarvis_type=j["type"] if j else "",
                    type_match=p.get("type_match", ""),
                    jarvis_type_rule=j["type_rule"] if j else "",
                    electrons=round(j["electrons"], 4) if j else "",
                    area_A2=round(j["area_A2"], 3) if j else "",
                    n_occ_regions=j["n_occupied_regions"] if j else "",
                    n_empty_regions=j["n_empty_regions"] if j else "",
                    dos_states_eV_cell=(
                        round(j["dos_states_eV_cell"], 4) if j else ""
                    ),
                    vF_mean_au=round(j["vF_mean_au"], 3) if j else "",
                    jarvis_vF_range_au=(
                        "%.3f-%.3f" % tuple(j["vF_range_au"]) if j else ""
                    ),
                    hzdr_vF_range=(
                        h.get("fermi_velocity_range_au", "") if h else ""
                    ),
                    n_dhva_orbits=(
                        sum(len(v) for v in j.get("dhva", {}).values())
                        if j
                        else ""
                    ),
                )
            )
        montage(folder, sym, pairs, JV / folder / f"compare_{folder}.png")
        nm = sum(1 for p in pairs if p["hzdr"] and p["jarvis"])
        nt = sum(1 for p in pairs if p.get("type_match"))
        row = dict(
            folder=folder,
            status="ok",
            jid=met.get("jid"),
            source=met.get("source_set"),
            spacegroup=met["spacegroup"],
            hzdr_a_A=round(jm.get("hzdr_a_A") or 0, 3),
            jarvis_a_A=round(ch.get("a", 0), 3),
            hzdr_c_A=round(jm.get("hzdr_c_A") or 0, 3) or "",
            jarvis_c_A=round(ch.get("c", 0), 3) if jm.get("hzdr_c_A") else "",
            band_offset=off,
            hzdr_bands=len(hb),
            jarvis_bands=len(jb),
            matched=nm,
            type_agree=nt,
            electron_count=round(
                met["totals"]["electron_count_from_bands"], 3
            ),
            nelect=met.get("nelect"),
            dos_EF_per_atom=round(met["totals"]["dos_EF_states_eV_atom"], 4),
            gamma_band=round(met["totals"]["gamma_band_mJ_mol_K2"], 3),
            plasma_eV=round(met["totals"]["plasma_eV"], 3),
            note=jm.get("note", ""),
        )
        rows.append(row)
        full.append(
            dict(
                row,
                pairs=[
                    {k: v for k, v in p.items() if k not in ("hzdr", "jarvis")}
                    for p in pairs
                ],
            )
        )
    JV.mkdir(exist_ok=True)
    (JV / "comparison.json").write_text(json.dumps(full, indent=2))
    for name, data in (("comparison.csv", rows), ("bands.csv", brows)):
        fields = []
        for r in data:
            fields += [f for f in r if f not in fields]
        with open(JV / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(data)
    ok = [r for r in rows if r["status"] == "ok"]
    tb = sum(r["hzdr_bands"] for r in ok)
    same = sum(r["hzdr_bands"] == r["jarvis_bands"] for r in ok)
    print(
        f"{len(ok)}/{len(rows)} entries compared; "
        f"bands matched {sum(r['matched'] for r in ok)}/{tb}; "
        f"type agreement {sum(r['type_agree'] for r in ok)}/"
        f"{sum(r['matched'] for r in ok)}; "
        f"same band count {same}"
        f"/{len(ok)} entries"
    )


if __name__ == "__main__":
    main()
