"""Download JARVIS-DFT calculations by JARVIS ID.

    from fermisurf.jarvis import fetch_vasprun
    xml = fetch_vasprun("JVASP-816")          # Al, optics run

The raw VASP files of JARVIS-DFT are published on figshare; their index is
read with jarvis-tools (``pip install jarvis-tools``). The linear-optics
run (OPT-LOPTICS) is used when available, else the self-consistent run
(DFT-SCF), as in FermisurfDB.
"""

import io
import urllib.request
import zipfile
from pathlib import Path

SOURCES = ("OPT-LOPTICS", "DFT-SCF")


def raw_file_url(jid, sources=SOURCES, store_dir=None):
    """Return (source, url) of the raw-file archive of a JARVIS ID."""
    try:
        from jarvis.db.figshare import data
    except ImportError as e:
        raise ImportError(
            "fetching JARVIS calculations needs jarvis-tools: "
            "pip install jarvis-tools"
        ) from e
    if store_dir is not None:
        Path(store_dir).mkdir(parents=True, exist_ok=True)
        store_dir = str(store_dir)
    raw = data("raw_files", store_dir=store_dir)
    for src in sources:
        for item in raw.get(src, []):
            if item["name"][:-4] == jid:
                return src, item["download_url"]
    raise KeyError(
        f"no raw files for {jid} in {', '.join(sources)}; "
        "only part of JARVIS-DFT has published raw files"
    )


def fetch_vasprun(jid, dest=None, sources=SOURCES, store_dir=None):
    """Download the vasprun.xml of a JARVIS ID; return its path.

    The file is saved as ``<dest>/<jid>_<source>_vasprun.xml`` (default
    ``dest``: current folder) and reused if it already exists.
    """
    dest = Path(dest or ".")
    for src in sources:
        cached = dest / f"{jid}_{src}_vasprun.xml"
        if cached.is_file():
            return cached
    src, url = raw_file_url(jid, sources, store_dir)
    with urllib.request.urlopen(url, timeout=600) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    name = next(n for n in z.namelist() if n.endswith("vasprun.xml"))
    dest.mkdir(parents=True, exist_ok=True)
    xml = dest / f"{jid}_{src}_vasprun.xml"
    xml.write_bytes(z.read(name))
    return xml
