"""Scrape the HZDR Fermi Surface Explorer into a local image database.

Source: https://www.hzdr.de/projects/fermisur/
(C. Lehmann, S. Sinning, P. Zahn, H. Wonn, I. Mertig; TU Dresden 1996-1998,
licensed CC BY-NC-ND 4.0)

Layout produced (next to this script):

    <Element>[_<phase>]/
        band<N>_<Element>[_<phase>][_spinup|_spindown].gif   Fermi surface
        ..._velocity.gif                                     colored by v_F
        ..._s.gif / _p.gif / _d.gif                          orbital character
        metadata.json
    index.json   (all elements in one file)
"""

import json
import re
import sys
import time
import urllib.request
from pathlib import Path

BASE = "https://www.hzdr.de/projects/fermisur/"
OUT = Path(__file__).resolve().parent
VARIANTS = {"f": "", "v": "_velocity", "s": "_s", "p": "_p", "d": "_d"}


def get(url, binary=False, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            return data if binary else data.decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                print(f"  FAILED {url}: {e}", file=sys.stderr)
                return None
            time.sleep(2)


def parse_element(page):
    """Return (name, symbol, phase, structure, spin_pol, bands)."""
    h2 = re.search(r"<h2>Fermi surfaces of (.*?)</h2>", page, re.S).group(1)
    m = re.match(r"(.*?)\s*(?:\((\w+)\))?\s*\((\w+)\)\s*$", h2.strip())
    name, phase, sym = m.group(1), m.group(2), m.group(3)
    struct = re.search(r"<p>Crystal structure:\s*(.*?)</p>", page, re.S)
    struct = re.sub(r"\s+", " ", struct.group(1)).strip() if struct else None
    spin_pol = "Majority" in page

    bands = []
    for row in re.findall(r"<tr>(.*?)</tr>", page, re.S):
        link = re.search(r'href="(\w+?)(\d)-(\d+)-([eh])\.html"', row)
        if not link:
            continue
        code, spin, band = (
            link.group(1),
            int(link.group(2)),
            int(link.group(3)),
        )
        eh = link.group(4)
        info = {"band": band, "page": f"{code}{spin}-{band}-{eh}.html"}
        if spin_pol:
            info["spin"] = "up" if spin == 1 else "down"
        t = re.search(r"Fermi surface type:\s*([^<]+)", row)
        if t:
            info["type"] = t.group(1).strip()
        v = re.search(r"Fermi velocity:\s*([^<]+)", row)
        if v:
            info["fermi_velocity_range_au"] = v.group(1).strip()
        info["_stem"] = (f"{code}{spin}-{band}", eh)
        bands.append(info)
    return name, sym, phase, struct, spin_pol, bands


def main():
    index = get(BASE + "index.html")
    pages = []
    for p in re.findall(r'href="([a-z]+)\.html"', index):
        if p != "index" and p not in pages:
            pages.append(p)
    print(f"{len(pages)} element pages")

    db = []
    for p in pages:
        page = get(BASE + p + ".html")
        if page is None:
            continue
        name, sym, phase, struct, spin_pol, bands = parse_element(page)
        folder = sym + (f"_{phase}" if phase else "")
        d = OUT / folder
        d.mkdir(exist_ok=True)
        print(f"{folder}: {name}, {struct}, {len(bands)} bands", flush=True)

        for b in bands:
            stem, eh = b.pop("_stem")
            tag = f"band{b['band']}_{sym}"
            if phase:
                tag += f"_{phase}"
            if spin_pol:
                tag += "_spin" + b["spin"]
            # which images exist on the band subpage
            sub = get(BASE + b["page"]) or ""
            pat = rf"bilder/{re.escape(stem)}([a-z])-{eh}\.gif"
            found = set(re.findall(pat, sub)) | {"f"}
            b["images"] = {}
            for k in "fvspd":
                if k not in found:
                    continue
                fn = f"{tag}{VARIANTS[k]}.gif"
                target = d / fn
                if not target.exists() or target.stat().st_size == 0:
                    data = get(f"{BASE}bilder/{stem}{k}-{eh}.gif", binary=True)
                    if data is None:
                        continue
                    target.write_bytes(data)
                key = {"f": "fermi_surface", "v": "velocity"}.get(k, k)
                b["images"][key] = fn
            b["page"] = BASE + b["page"]

        meta = {
            "element": sym,
            "name": name,
            "phase": phase,
            "crystal_structure": struct,
            "spin_polarized": spin_pol,
            "source": BASE + p + ".html",
            "bands": bands,
        }
        (d / "metadata.json").write_text(json.dumps(meta, indent=2))
        db.append({"folder": folder, **meta})

    (OUT / "index.json").write_text(json.dumps(db, indent=2))
    print("done")


if __name__ == "__main__":
    main()
