"""geofetch: download the geostationary imagery a fetch list asks for, into the layout contrailstereo reads.

    python -m geofetch fetch.csv [--goes DIR] [--fci DIR] [--channels 13,15] [--dry-run]
    python -m geofetch migrate OLD_GOES_CACHE [--goes DIR] [--copy] [--dry-run]

The fetch list is the CSV contrailstereo's ``check`` (and ec-collocation) write: columns contrail_id, kind, sat, sector, t0, t1, lat, lon,
name, chunks, why (contrailstereo.io.Missing). Rows of kind "scan" are fetched; "era5" and "time_model" rows are reported and left to
ec-collocation's era5 stage and to a one-off download of the ABI Time Model. The roots default to CONTRAILSTEREO_GOES / CONTRAILSTEREO_FCI.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd

from .fci import Fci
from .goes import Goes, migrate

__version__ = "0.1.0"
log = logging.getLogger("geofetch")
COLUMNS = ["contrail_id", "kind", "sat", "sector", "t0", "t1", "lat", "lon", "name", "chunks", "why"]
MTG = 100


def read(path) -> pd.DataFrame:
    """The fetch list, one row per distinct request (the contrail_id, lat, lon and why of duplicates dropped)."""
    F = pd.read_csv(path, dtype={"name": str, "chunks": str, "sector": str})
    missing = set(COLUMNS) - set(F.columns)
    if missing:
        raise ValueError(f"{path}: not a fetch list (missing columns {sorted(missing)})")
    F[["name", "chunks", "sector"]] = F[["name", "chunks", "sector"]].fillna("")
    return F.drop_duplicates(["kind", "sat", "sector", "t0", "t1", "name", "chunks"]).reset_index(drop=True)


def fetch(path, goes=None, fci=None, channels=(13, 15), dry_run=False, goes_fs=None, fci_store=None) -> pd.DataFrame:
    """Every scan row of the fetch list; returns one row per request with the files it gave (or the error)."""
    F = read(path)
    goes = Path(goes or os.environ["CONTRAILSTEREO_GOES"])
    G, M = Goes(goes, goes_fs, channels), None
    out = []
    for r in F.to_dict("records"):
        if r["kind"] != "scan":
            out.append(dict(r, files=0, status=f"not imagery: {r['kind']} left to " + ("ec-collocation's era5 stage" if r["kind"] == "era5" else "a manual download")))
            continue
        try:
            if int(r["sat"]) == MTG:
                M = M or Fci(Path(fci or os.environ["CONTRAILSTEREO_FCI"]), fci_store)
                files = M.fetch(r, dry_run)
            else:
                files = G.fetch(r, dry_run)
            out.append(dict(r, files=len(files), status="ok" if files else "none found"))
        except Exception as e:                                              # noqa: BLE001
            out.append(dict(r, files=0, status=f"{type(e).__name__}: {str(e)[:200]}"))
            log.error("%s %s %s: %s", r["sat"], r["t0"], r["name"], e)
    return pd.DataFrame(out)


__all__ = ["fetch", "read", "migrate", "Goes", "Fci"]
