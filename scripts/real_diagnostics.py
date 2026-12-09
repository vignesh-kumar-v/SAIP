"""Exploratory diagnostics for the real-data study: why did the signals rank stuck moments near chance?

Reported as exploratory in the paper; they never replace the pre-registered result. Prints only counts, rates and
app categories (never window titles), so the output can be shared.

    python scripts/real_diagnostics.py ROWS --data data/real --every titles_every.json --fused titles_fused.json
"""
from __future__ import annotations

import argparse
import bisect
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from classifier.categories import AI_TOOLS, WORK_SURFACES, category      # noqa: E402
from classifier.loader import load_export                                # noqa: E402
from llm.calibration import apply, auroc, load_temperatures              # noqa: E402


def _au(x, y) -> str:
    y = np.asarray(y, bool)
    return f"{auroc(list(x), list(y)):.3f}" if 0 < y.sum() < len(y) else "  -  "


def front_category(data: Path):
    """A function t -> category of the window in front at epoch t, from every imported day's export."""
    starts, ends, cats = [], [], []
    for rec in json.loads((data / "index.json").read_text(encoding="utf-8")):
        if rec.get("excluded"):
            continue
        tr = load_export(data / rec["path"] / "aw-export.json")
        for e in tr.streams["window"]:
            starts.append(e["t"]); ends.append(e["t"] + e["duration"]); cats.append(category(e["data"]))
    order = np.argsort(starts)
    starts, ends, cats = np.array(starts)[order], np.array(ends)[order], [cats[i] for i in order]

    def at(t: float) -> str:
        i = bisect.bisect_right(starts, t) - 1
        return cats[i] if i >= 0 and ends[i] >= t - 5 else "none"
    return at


def spells(data: Path) -> list[tuple[float, float]]:
    out = []
    for rec in json.loads((data / "index.json").read_text(encoding="utf-8")):
        if rec.get("excluded"):
            continue
        for x in map(json.loads, (data / rec["path"] / "labels.jsonl").read_text(encoding="utf-8").splitlines()):
            if x["state"] == "stuck":
                ts = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
                out.append((ts(x["start"]), ts(x["end"])))
    return sorted(out)


def group(cat: str) -> str:
    if cat in ("editor", "terminal", "terminal_editor"):
        return "coding (editor, terminal)"
    if cat in AI_TOOLS:
        return "AI chat or agent"
    if cat in ("browser", "web_work", "office"):
        return "browser, documents"
    if cat == "media":
        return "video or music (media)"
    if cat in ("lock", "none"):
        return "locked or no window"
    return f"other apps (incl. games): {cat}" if cat != "other" else "other apps (incl. games)"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--every", required=True, help="PRISM's calibration (Platt, every tick)")
    ap.add_argument("--fused", required=True, help="SAIP's fused calibration")
    a = ap.parse_args(argv)
    data = Path(a.data)
    rows = [json.loads(x) for x in Path(a.rows).read_text(encoding="utf-8").splitlines() if x.strip()]
    te, tf = load_temperatures(Path(a.every)), load_temperatures(Path(a.fused))
    t = np.array([r["t"] for r in rows]); s = np.array([r["stuck_score"] for r in rows])
    y = np.array([r["state"] == "stuck" for r in rows]); flow = np.array([r["state"] == "flow" for r in rows])
    p_model = np.array([apply(r["p_need_raw"], te, "need") for r in rows])
    p_fused = np.array([apply(r["p_need_raw"], tf, "need", s=r["stuck_score"]) for r in rows])
    at = front_category(data)
    cats = [at(x) for x in t]
    groups = np.array([group(c) for c in cats])
    print(f"EXPLORATORY diagnostics: {a.rows}   ticks {len(rows)}   stuck {y.mean():.1%}   flow {flow.mean():.1%}")

    print("\n1. Ranking of stuck ticks (AUROC) per day")
    print(f"  {'day (local)':12s}{'ticks':>7s}{'stuck':>7s}{'classifier':>12s}{'model':>8s}{'fused':>8s}")
    tz = None
    idx = json.loads((data / "index.json").read_text(encoding="utf-8"))
    for rec in idx:
        if rec.get("excluded"):
            continue
        m = json.loads((data / rec["path"] / "manifest.json").read_text(encoding="utf-8"))
        tz = m["tz_offset_min"]
        a0 = datetime.fromisoformat(rec["date"]).replace(tzinfo=timezone.utc).timestamp() - tz * 60
        k = (t >= a0) & (t < a0 + 86400)
        print(f"  {rec['date']:12s}{k.sum():7d}{y[k].mean() if k.any() else 0:7.1%}{_au(s[k], y[k]):>12s}"
              f"{_au(p_model[k], y[k]):>8s}{_au(p_fused[k], y[k]):>8s}")

    print("\n2. Where the stuck time was: the app category in front (as the classifier sees it)")
    print(f"  {'category':34s}{'ticks':>7s}{'stuck ticks':>12s}{'stuck rate':>11s}{'share of all stuck':>20s}"
          f"{'classifier':>11s}{'model':>7s}{'fused':>7s}")
    for g in sorted(set(groups), key=lambda g: -(y & (groups == g)).sum()):
        k = groups == g
        print(f"  {g[:34]:34s}{k.sum():7d}{(y & k).sum():12d}{y[k].mean():11.1%}{(y & k).sum() / max(y.sum(), 1):20.1%}"
              f"{_au(s[k], y[k]):>11s}{_au(p_model[k], y[k]):>7s}{_au(p_fused[k], y[k]):>7s}")
    work = np.isin(cats, list(WORK_SURFACES | AI_TOOLS))
    print(f"  stuck ticks on surfaces the classifier counts as work or AI tools: {(y & work).sum()} of {y.sum()} "
          f"({(y & work).sum() / max(y.sum(), 1):.0%})")
    k = work
    print(f"  ranking on those ticks only: classifier {_au(s[k], y[k])}   model {_au(p_model[k], y[k])}   "
          f"fused {_au(p_fused[k], y[k])}")

    print("\n3. Coarse labels: does the ranking improve if a tick within 5 minutes of a stuck spell counts as stuck?")
    sp = spells(data)
    near = np.array([any(a0 - 300 <= x < b0 + 300 for a0, b0 in sp) for x in t])
    print(f"  ticks counted stuck: {near.mean():.1%} (was {y.mean():.1%})   classifier {_au(s, near)}   "
          f"model {_au(p_model, near)}   fused {_au(p_fused, near)}")

    print("\n4. Same speaking budget for every signal: speak at the top X% of ticks by each one's score")
    print(f"  {'budget':>7s}  {'signal':11s}{'spells caught':>15s}{'precision':>11s}{'flow ticks hit':>16s}")
    for budget in (0.05, 0.10, 0.20):
        for name, score in (("classifier", s), ("model", p_model), ("fused", p_fused)):
            k = max(1, int(round(budget * len(rows))))
            spoke = np.zeros(len(rows), bool)
            spoke[np.argsort(-score, kind="stable")[:k]] = True
            caught = sum(any(spoke[i] for i in np.flatnonzero((t >= a0) & (t < b0))) for a0, b0 in sp)
            print(f"  {budget:7.0%}  {name:11s}{caught:>9d} of {len(sp):<3d}{(spoke & y).sum() / k:11.1%}"
                  f"{(spoke & flow).sum() / max(flow.sum(), 1):16.1%}")
        rnd = budget
        print(f"  {budget:7.0%}  {'(random)':11s}{'':>15s}{y.mean():11.1%}{rnd:16.1%}")
    print("\nAll of the above is exploratory: chosen after the pre-registered result was seen.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
