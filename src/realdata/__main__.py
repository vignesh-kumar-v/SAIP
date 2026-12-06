"""python -m realdata import | summary

  import    add one person's reviewed days: an ActivityWatch export plus the labels file from tools/label.html
  summary   list the imported days, what was labelled, and which days the protocol excludes
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .importer import import_person


def cmd_import(a) -> int:
    words = [w.strip() for w in (a.redact or "").split(",") if w.strip()]
    if a.redact_file:
        words += [w.strip() for w in Path(a.redact_file).read_text(encoding="utf-8").splitlines() if w.strip()]
    try:
        dates = [d.strip() for d in (a.dates or "").split(",") if d.strip()] or None
        days = import_person(Path(a.export), Path(a.labels), Path(a.out), a.participant, words, a.no_titles, dates)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"{'date':12s}{'active h':>9s}{'stuck min':>10s}{'spells':>7s}{'focused min':>12s}{'redacted':>9s}"
          f"{'labelled after':>16s}")
    for d in days:
        delay = f"{d.delay_days:.1f} days" if d.delay_days is not None else "?"
        print(f"{d.date:12s}{d.active_h:9.1f}{d.stuck_min:10.0f}{d.stuck_spells:7d}{d.focused_min:12.0f}"
              f"{d.redacted:9d}{delay:>16s}" + (f"   EXCLUDED: {d.excluded}" if d.excluded else ""))
        for w in d.warnings:
            print(f"   warning: {w}")
    import hashlib
    print(f"\nlabels file SHA-256: {hashlib.sha256(Path(a.labels).read_bytes()).hexdigest()}")
    print(f"written to {a.out} (git ignores data/: keep it off GitHub)")
    return 0


def cmd_summary(a) -> int:
    path = Path(a.data) / "index.json"
    if not path.is_file():
        print(f"no real days yet ({path} missing)", file=sys.stderr)
        return 2
    index = json.loads(path.read_text(encoding="utf-8"))
    tot = dict(days=0, h=0.0, stuck=0.0, spells=0, focused=0.0)
    print(f"{'person':8s}{'user':>5s}  {'date':12s}{'active h':>9s}{'stuck min':>10s}{'spells':>7s}{'focused min':>12s}"
          f"{'labelled after':>16s}")
    for r in index:
        m = json.loads((Path(a.data) / r["path"] / "manifest.json").read_text(encoding="utf-8"))
        dl = m.get("label_delay_days")
        delay = f"{dl:.1f} days" if dl is not None else "?"
        print(f"{r['participant']:8s}{r['user']:5d}  {r['date']:12s}{m['active_hours']:9.1f}{m['stuck_minutes']:10.0f}"
              f"{m['stuck_spells']:7d}{m['focused_minutes']:12.0f}{delay:>16s}" + (f"   EXCLUDED: {r['excluded']}"
                                                                         if r.get("excluded") else ""))
        if not r.get("excluded"):
            tot["days"] += 1; tot["h"] += m["active_hours"]; tot["stuck"] += m["stuck_minutes"]
            tot["spells"] += m["stuck_spells"]; tot["focused"] += m["focused_minutes"]
    print(f"\nincluded: {tot['days']} days, {tot['h']:.1f} active hours, {tot['stuck']:.0f} stuck minutes in "
          f"{tot['spells']} spells, {tot['focused']:.0f} focused minutes")
    print("\nlabels files (commit these fingerprints before any model run):")
    for pid, digest in sorted({(r["participant"], r.get("labels_sha256", "?")) for r in index}):
        print(f"  {pid:8s} {digest}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m realdata", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("import", help="add one person's reviewed days")
    i.add_argument("--export", required=True, help="the ActivityWatch export (aw-buckets-export.json)")
    i.add_argument("--labels", required=True, help="the labels file saved from tools/label.html")
    i.add_argument("--participant", help="a code such as P1 (default: the one in the labels file); never a name")
    i.add_argument("--out", default="data/real", help="where the real days go (default data/real)")
    i.add_argument("--redact", help="comma-separated words: any window whose app, title or URL contains one has its "
                                    "title replaced by [private]")
    i.add_argument("--redact-file", help="a file with one such word per line")
    i.add_argument("--dates", help="comma-separated dates to import (default: every reviewed day); the main and the "
                                   "older days go to different --out folders (see the protocol's amendment)")
    i.add_argument("--no-titles", action="store_true", help="drop every window title (only the no-titles setting "
                                                            "can then be run)")
    i.set_defaults(fn=cmd_import)
    s = sub.add_parser("summary", help="list the imported days")
    s.add_argument("--data", default="data/real")
    s.set_defaults(fn=cmd_summary)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
