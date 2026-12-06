"""MTG FCI L1c FDHSI chunks from EUMETSAT's Data Store, one folder per repeat cycle under the product's name.

    <root>/W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-1C-RRAD-FDHSI-FD--..._OPE_20250101120007_20250101120927_..._0072_0000/
        ..._CHK-BODY_..._0072_0031.nc

Only the chunks a row lists are fetched. Credentials: EUMDAC_KEY and EUMDAC_SECRET (or typed once); never written anywhere.
Ported from contrailstereo v0.3 data.fci.
"""
from __future__ import annotations

import logging
import os
import re
from getpass import getpass
from pathlib import Path

import pandas as pd

log = logging.getLogger("geofetch")

COLLECTION = "EO:EUM:DAT:0662"


def chunk_no(name) -> int | None:
    m = re.search(r"_(\d{4})_(\d{4})\.nc$", Path(str(name)).name)
    return int(m.group(2)) if m else None


def _naive(t):
    t = pd.Timestamp(t)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t


class Fci:
    """Search and download through eumdac (or a stand-in with ``cycles(t0, t1)`` and ``download(product, entry, local)``)."""

    def __init__(self, root, store=None):
        self.root, self.store = Path(root), store

    def _collection(self):
        if self.store is None:
            import eumdac
            key = os.environ.get("EUMDAC_KEY") or getpass("EUMETSAT consumer key: ")
            secret = os.environ.get("EUMDAC_SECRET") or getpass("EUMETSAT consumer secret: ")
            self.store = _Eumdac(eumdac.DataStore(eumdac.AccessToken((key, secret))).get_collection(COLLECTION))
        return self.store

    def fetch(self, row, dry_run=False) -> list[Path]:
        """The listed chunks of every repeat cycle starting in [t0, t1]."""
        want = sorted({int(k) for k in str(row.get("chunks") or "").split(";") if k.strip()})
        if not want:
            log.warning("FCI row without chunks (%s .. %s): nothing fetched", row["t0"], row["t1"])
            return []
        out = []
        for prod, entries in self._collection().cycles(_naive(row["t0"]), _naive(row["t1"])):
            folder = self.root / str(prod).replace(":", "_")
            by_no = {chunk_no(e): e for e in entries if "CHK-BODY" in e and e.endswith(".nc")}
            for k in want:
                if k not in by_no:
                    log.warning("%s: chunk %d not in the product", prod, k); continue
                dest = folder / Path(by_no[k]).name
                if not (dest.exists() or dry_run):
                    folder.mkdir(parents=True, exist_ok=True)
                    part = dest.with_name(dest.name + f".part{os.getpid()}")
                    self.store.download(prod, by_no[k], part)
                    os.replace(part, dest)
                out.append(dest)
        return out


class _Eumdac:
    """The two calls Fci needs, on an eumdac collection."""

    def __init__(self, coll):
        self.coll = coll

    def cycles(self, t0, t1):
        """(product, entry names) of the repeat cycles whose sensing starts in [t0, t1]."""
        prods = self.coll.search(dtstart=(t0 - pd.Timedelta(minutes=1)).to_pydatetime(), dtend=(t1 + pd.Timedelta(minutes=11)).to_pydatetime())
        return [(p, list(p.entries)) for p in prods if t0 - pd.Timedelta(seconds=1) <= _naive(p.sensing_start) <= t1 + pd.Timedelta(seconds=1)]

    def download(self, prod, entry, local):
        with prod.open(entry=entry) as src, open(local, "wb") as f:
            for block in iter(lambda: src.read(1 << 20), b""):
                f.write(block)
