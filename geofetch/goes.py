"""GOES ABI scans from NOAA's open bucket (anonymous S3) into the bucket's own layout, and the move of a v0.3 cache into it.

    <root>/noaa-goes16/ABI-L2-CMIPC/2025/001/09/OR_ABI-L2-CMIPC-M6C13_G16_s20250010901173_e..._c....nc

The CMIP files of the BTD channels (13 and 15 by default) are fetched rather than the MCMIP file: one scan's two CMIP files are a small
part of its MCMIP file, and contrailstereo reads either. A row naming an MCMIP file is served with the CMIP files of the same scan.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
from pathlib import Path

import pandas as pd

log = logging.getLogger("geofetch")

LAYOUT = "noaa-goes{sat}/ABI-L2-{product}{sector}/{hour:%Y/%j/%H}"      # contrailstereo.io.GOES_DIR
NAME_RE = re.compile(r"OR_ABI-L2-(M?CMIP)([CF])-M(\d)(?:C(\d\d))?_G(\d\d)_s(\d{14})_e(\d{14})")
SAME_SCAN_S = 1.0


def stamp(s: str) -> pd.Timestamp:
    """sYYYYJJJHHMMSSs -> Timestamp."""
    return pd.to_datetime(s[:13], format="%Y%j%H%M%S") + pd.Timedelta(milliseconds=100 * int(s[13]))


def parse(name: str):
    """(product, sector, sat, channel or None, start) of an ABI L2 CMIP / MCMIP name; None if it is not one."""
    m = NAME_RE.search(Path(str(name)).name)
    if not m:
        return None
    return dict(product=m.group(1), sector=m.group(2), sat=int(m.group(5)), channel=int(m.group(4)) if m.group(4) else None,
                start=stamp(m.group(6)))


def s3():
    """Anonymous access to the NOAA buckets."""
    import s3fs
    return s3fs.S3FileSystem(anon=True)


class Goes:
    """Listing and download through a filesystem object with ``ls(path)`` and ``get(remote, local)`` (s3fs, or a stand-in)."""

    def __init__(self, root, fs=None, channels=(13, 15)):
        self.root, self.fs, self.channels = Path(root), fs, tuple(int(c) for c in channels)
        self._ls = {}

    def _list(self, key):
        if key not in self._ls:
            fs = self.fs if self.fs is not None else s3()
            self.fs = fs
            try:
                self._ls[key] = [Path(p).name for p in fs.ls(key)]
            except FileNotFoundError:
                self._ls[key] = []
        return self._ls[key]

    def scans(self, sat, sector, t0, t1):
        """{start: [bucket keys of the channels' CMIP files]} of the scans starting in [t0, t1] that have every channel."""
        t0, t1 = pd.Timestamp(t0), pd.Timestamp(t1)
        found = {}
        for hour in pd.date_range(t0.floor("h"), t1.floor("h"), freq="h"):
            folder = LAYOUT.format(sat=sat, product="CMIP", sector=sector, hour=hour)
            for name in self._list(folder):
                p = parse(name)
                if p and p["channel"] in self.channels and t0 - pd.Timedelta(seconds=SAME_SCAN_S) <= p["start"] <= t1 + pd.Timedelta(seconds=SAME_SCAN_S):
                    found.setdefault(p["start"].floor("s"), {})[p["channel"]] = f"{folder}/{name}"
        return {t: [d[c] for c in self.channels] for t, d in sorted(found.items()) if set(d) == set(self.channels)}

    def get(self, key, dry_run=False) -> Path:
        """One bucket key to <root>/<key> (skipped if there); returns the local path."""
        dest = self.root / key
        if dest.exists() or dry_run:
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + f".part{os.getpid()}")
        self.fs.get(key, str(part))
        os.replace(part, dest)
        return dest

    def fetch(self, row, dry_run=False) -> list[Path]:
        """The scan(s) one fetch-list row asks for: the named scan, or every scan of sat / sector starting in [t0, t1]."""
        sat, sector = int(row["sat"]), str(row["sector"])
        if isinstance(row.get("name"), str) and row["name"]:
            p = parse(row["name"])
            t0 = t1 = p["start"]
            sector = p["sector"]
        else:
            t0, t1 = pd.Timestamp(row["t0"]), pd.Timestamp(row["t1"])
        scans = self.scans(sat, sector, t0, t1)
        if not scans:
            log.warning("G%d %s: no scan starting in %s .. %s in the bucket", sat, sector, t0, t1)
        return [self.get(k, dry_run) for keys in scans.values() for k in keys]


def migrate(old_dir, root, copy=False, dry_run=False) -> pd.DataFrame:
    """Move (or copy) a v0.3 cache (G16_C13_YYYYmmddHHMM_C.nc, any folders) into the bucket layout under root, each file under the name
    its ``dataset_name`` attribute gives. Files without one are left where they are and listed."""
    import netCDF4
    rows = []
    for f in sorted(Path(old_dir).rglob("G[0-9][0-9]_C[0-9][0-9]_*.nc")):
        try:
            with netCDF4.Dataset(str(f)) as d:
                name = str(d.getncattr("dataset_name")) if "dataset_name" in d.ncattrs() else ""
        except OSError as e:
            rows.append(dict(old=str(f), new="", action=f"unreadable: {e}")); continue
        p = parse(name)
        if p is None:
            rows.append(dict(old=str(f), new="", action="no dataset_name: left in place")); continue
        new = Path(root) / LAYOUT.format(sat=p["sat"], product=p["product"], sector=p["sector"], hour=p["start"]) / (name if name.endswith(".nc") else name + ".nc")
        if new.exists():
            rows.append(dict(old=str(f), new=str(new), action="already there")); continue
        if not dry_run:
            new.parent.mkdir(parents=True, exist_ok=True)
            (shutil.copy2 if copy else shutil.move)(str(f), str(new))
        rows.append(dict(old=str(f), new=str(new), action="copied" if copy else "moved"))
    return pd.DataFrame(rows, columns=["old", "new", "action"])
