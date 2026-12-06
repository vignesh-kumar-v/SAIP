"""Turn a real ActivityWatch export and a person's own labels into day folders the benchmark can read.

Each day becomes `data/real/userNNN/YYYY-MM-DD/` with the same files a synthetic day has: `aw-export.json` (that
day's events only) and `labels.jsonl` (the person's stuck and focused intervals), plus `manifest.json`. The day is
listed in `data/real/index.json`, so `python -m llm replay --data data/real --split real` runs every gate on it
exactly as on synthetic days.

Only days the person marked as reviewed are imported: a reviewed day means every stuck spell in it was marked, so
unmarked time can be read as "not stuck". The labels come from the labelling page (`tools/label.html`), which the
person fills in before seeing anything SAIP produced. Nothing here reads SAIP's output.

Real exports are personal telemetry. They stay under `data/`, which git ignores. Titles can be redacted by keyword
or dropped entirely before anything leaves the machine.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

LABEL_FORMAT = "saip-labels/1"
FIRST_USER_ID = 101                 # real people are 101, 102, ...: never confused with synthetic people 1 to 30
MIN_ACTIVE_HOURS = 2.0              # fixed in docs/Real_Data_Study.md before any data: shorter days are excluded
STATE_FOR = {"stuck": "stuck", "focused": "flow"}
NEEDED = {"currentwindow": "window", "afkstatus": "afk", "os.hid.input": "input"}
REDACTED = "[private]"
# SAIP's own windows (its dashboard "SAIP · possibly stuck", its pop-ups, a terminal running `saip run`) would tell the
# model what SAIP thought. On days recorded while SAIP was running, their titles are always blanked.
ALWAYS_REDACT = ["SAIP", "saip run", "saip doctor"]


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _iso(d: datetime) -> str:
    return d.astimezone(timezone.utc).isoformat()


@dataclass
class DaySummary:
    date: str
    active_h: float
    stuck_min: float
    stuck_spells: int
    focused_min: float
    redacted: int
    excluded: str = ""
    delay_days: float | None = None
    warnings: list = field(default_factory=list)


def load_labels(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != LABEL_FORMAT:
        raise ValueError(f"{path} is not a labels file from tools/label.html (format {data.get('format')!r})")
    for date, day in data.get("days", {}).items():
        for iv in day.get("intervals", []):
            if iv.get("state") not in STATE_FOR:
                raise ValueError(f"{path}: {date}: unknown state {iv.get('state')!r} (use stuck or focused)")
            if _ts(iv["end"]) <= _ts(iv["start"]):
                raise ValueError(f"{path}: {date}: an interval ends before it starts ({iv['start']} to {iv['end']})")
    return data


def _merge(intervals: list) -> list:
    """Sort and join overlapping or touching intervals of the same state."""
    out = []
    for iv in sorted(intervals, key=lambda x: (_ts(x["start"]), x["state"])):
        if out and out[-1]["state"] == iv["state"] and _ts(iv["start"]) <= _ts(out[-1]["end"]):
            if _ts(iv["end"]) > _ts(out[-1]["end"]):
                out[-1]["end"] = iv["end"]
        else:
            out.append({"start": iv["start"], "end": iv["end"], "state": iv["state"]})
    return out


def _crop(events: list, a: datetime, b: datetime) -> list:
    """Events overlapping [a, b), clipped to it."""
    out = []
    for e in events:
        s = _ts(e["timestamp"])
        f = s + timedelta(seconds=float(e["duration"]))
        if f <= a or s >= b:
            continue
        s2, f2 = max(s, a), min(f, b)
        out.append({"timestamp": _iso(s2), "duration": (f2 - s2).total_seconds(), "data": dict(e["data"])})
    out.sort(key=lambda e: e["timestamp"], reverse=True)          # ActivityWatch exports are newest first
    return out


def _redact(events: list, words: list[str], strip_titles: bool) -> int:
    pat = re.compile("|".join(re.escape(w) for w in words), re.I) if words else None
    n = 0
    for e in events:
        d = e["data"]
        text = " ".join(str(d.get(k, "")) for k in ("app", "title", "url"))
        if strip_titles or (pat and pat.search(text)):
            if d.get("title") or d.get("url"):
                n += 1
            d["title"] = "" if strip_titles else REDACTED
            d.pop("url", None)
    return n


def _active_hours(afk_events: list) -> float:
    return sum(e["duration"] for e in afk_events if e["data"].get("status") == "not-afk") / 3600


def label_delay_days(date: str, tz_offset_min: int, created: str | None) -> float | None:
    """Days between the end of the labelled day and the moment the labels file was saved (recorded, see protocol)."""
    if not created:
        return None
    try:
        end = datetime.fromisoformat(date).replace(tzinfo=timezone(timedelta(minutes=tz_offset_min))) + timedelta(days=1)
        return round((_ts(created) - end).total_seconds() / 86400, 2)
    except ValueError:
        return None


def import_day(export: dict, date: str, day_labels: dict, tz_offset_min: int, out_dir: Path,
               redact_words: list[str], strip_titles: bool, participant: str, labels_sha256: str = "",
               delay_days: float | None = None) -> DaySummary:
    local = timezone(timedelta(minutes=tz_offset_min))
    a = datetime.fromisoformat(date).replace(tzinfo=local)
    b = a + timedelta(days=1)
    buckets, redacted = {}, 0
    found = set()
    for bid, bucket in export["buckets"].items():
        typ = bucket.get("type")
        if typ not in NEEDED and typ not in ("app.terminal.command", "app.fs.activity"):
            continue                                               # web, editor and other buckets are not used
        events = _crop(bucket.get("events", []), a, b)
        if not events:
            continue
        found.add(typ)
        if typ == "currentwindow":
            redacted += _redact(events, ALWAYS_REDACT + list(redact_words), strip_titles)
        buckets[bid] = {k: v for k, v in bucket.items() if k != "events"} | {"events": events}
    missing = [NEEDED[t] for t in NEEDED if t not in found]
    if missing:
        raise ValueError(f"{date}: no {', '.join(missing)} events in the export for this day"
                         + (" (turn on aw-watcher-input: see docs/Real_Data_Study.md)" if "input" in missing else ""))
    afk = next(bk["events"] for bk in buckets.values() if bk.get("type") == "afkstatus")
    active_h = _active_hours(afk)

    labs = _merge(day_labels.get("intervals", []))
    warnings = []
    rows = []
    for k, iv in enumerate(labs):
        s, f = max(_ts(iv["start"]), a), min(_ts(iv["end"]), b)
        if f <= s:
            warnings.append(f"interval {iv['start']} to {iv['end']} lies outside {date}; skipped")
            continue
        rows.append({"segment": k, "state": STATE_FOR[iv["state"]], "subtype": "self_report", "outcome": None,
                     "sensitive": False, "topic": None, "meta": {}, "start": _iso(s), "end": _iso(f),
                     "duration_s": (f - s).total_seconds()})
    stuck = [r for r in rows if r["state"] == "stuck"]
    summary = DaySummary(date, active_h, sum(r["duration_s"] for r in stuck) / 60, len(stuck),
                         sum(r["duration_s"] for r in rows if r["state"] == "flow") / 60, redacted, "", warnings)
    if active_h < MIN_ACTIVE_HOURS:
        summary.excluded = f"only {active_h:.1f} h active (the protocol needs {MIN_ACTIVE_HOURS:g})"

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "aw-export.json").write_text(json.dumps({"buckets": buckets}), encoding="utf-8")
    (out_dir / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps({
        "source": "real", "participant": participant, "date": date, "tz_offset_min": tz_offset_min,
        "active_hours": round(active_h, 3), "stuck_minutes": round(summary.stuck_min, 1),
        "stuck_spells": summary.stuck_spells, "focused_minutes": round(summary.focused_min, 1),
        "titles": "dropped" if strip_titles else ("redacted by keyword" if redact_words else "kept"),
        "titles_redacted": redacted, "excluded": summary.excluded, "labels_sha256": labels_sha256,
        "label_delay_days": delay_days,
        "imported": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=2), encoding="utf-8")
    return summary


def user_id_for(root: Path, participant: str) -> int:
    path = root / "participants.json"
    ids = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if participant not in ids:
        ids[participant] = FIRST_USER_ID + len(ids)
        root.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(ids, indent=2), encoding="utf-8")
    return ids[participant]


def import_person(export_path: Path, labels_path: Path, root: Path, participant: str | None = None,
                  redact_words: list[str] | None = None, strip_titles: bool = False,
                  dates: list[str] | None = None) -> list[DaySummary]:
    labels = load_labels(labels_path)
    digest = hashlib.sha256(Path(labels_path).read_bytes()).hexdigest()   # committed before any model run: see the protocol
    participant = participant or labels.get("participant") or "P?"
    export = json.loads(Path(export_path).read_text(encoding="utf-8"))
    if "buckets" not in export:
        raise ValueError(f"{export_path} is not an ActivityWatch export (no 'buckets')")
    user = user_id_for(root, participant)
    index_path = root / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else []
    index = [r for r in index if r["user"] != user]                # re-importing a person replaces their days
    out = []
    reviewed = sorted(d for d, day in labels.get("days", {}).items() if day.get("reviewed"))
    if dates:
        missing = sorted(set(dates) - set(reviewed))
        if missing:
            raise ValueError(f"{labels_path}: {', '.join(missing)} not labelled and marked reviewed")
        reviewed = sorted(dates)
    if not reviewed:
        raise ValueError(f"{labels_path}: no day is marked as reviewed; mark each finished day on the labelling page")
    for n, date in enumerate(reviewed, 1):
        rel = f"user{user}/{date}"
        tz = int(labels.get("tz_offset_min", 0))
        delay = label_delay_days(date, tz, labels.get("created"))
        s = import_day(export, date, labels["days"][date], tz, root / rel,
                       redact_words or [], strip_titles, participant, digest, delay)
        s.delay_days = delay
        index.append({"user": user, "day": n, "date": date, "path": rel, "participant": participant,
                      "source": "real", "labels_sha256": digest, **({"excluded": s.excluded} if s.excluded else {})})
        out.append(s)
    index.sort(key=lambda r: (r["user"], r["date"]))
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    return out
