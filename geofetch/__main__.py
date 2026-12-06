"""python -m geofetch FETCH_CSV ... | python -m geofetch migrate OLD_DIR ..."""
import argparse
import logging
import os
import sys

from . import fetch, migrate


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if argv and argv[0] == "migrate":
        a = argparse.ArgumentParser(prog="geofetch migrate", description="move a v0.3 GOES cache into NOAA's bucket layout")
        a.add_argument("old"); a.add_argument("--goes", default=os.environ.get("CONTRAILSTEREO_GOES"))
        a.add_argument("--copy", action="store_true", help="copy instead of moving")
        a.add_argument("--link", action="store_true", help="hard-link instead of moving: the old names keep working, no extra disk")
        a.add_argument("--dry-run", action="store_true", help="change nothing; write what would happen to --report")
        a.add_argument("--workers", type=int, default=8); a.add_argument("--limit", type=int, default=None, help="only the first N files")
        a.add_argument("--report", default="geofetch_migrate.csv", help="one row per file: old, new, action")
        o = a.parse_args(argv[1:])
        if not o.goes:
            a.error("--goes (or CONTRAILSTEREO_GOES) is needed")
        if o.copy and o.link:
            a.error("--copy or --link, not both")
        R = migrate(o.old, o.goes, o.copy, o.dry_run, o.link, o.workers, o.limit)
        R.to_csv(o.report, index=False)
        print(R.action.value_counts().to_string() if len(R) else "no v0.3 files found"); print(f"report: {o.report}")
        return 0
    a = argparse.ArgumentParser(prog="geofetch", description="download the GOES / MTG imagery of a fetch list")
    a.add_argument("csv"); a.add_argument("--goes", default=os.environ.get("CONTRAILSTEREO_GOES"))
    a.add_argument("--fci", default=os.environ.get("CONTRAILSTEREO_FCI")); a.add_argument("--channels", default="13,15")
    a.add_argument("--dry-run", action="store_true", help="list what would be fetched (the listings are still read)")
    o = a.parse_args(argv)
    R = fetch(o.csv, o.goes, o.fci, tuple(int(c) for c in o.channels.split(",")), o.dry_run)
    print(R.status.value_counts().to_string() if len(R) else "empty fetch list")
    return 0 if len(R) == 0 or R.status.isin(["ok"]).any() or R.status.str.startswith("not imagery").all() else 1


if __name__ == "__main__":
    sys.exit(main())