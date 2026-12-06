"""Step 1: pick moments from a real ActivityWatch export and write what each judge will read.

For every picked moment two texts are written:

* `before`: exactly the summary SAIP's model gets at that moment (llm/context.py, window titles on): the last five
  minutes. This is what SAIP and PRISM's gate are scored on.
* `after`: the two minutes that followed. Only the judges see it. With hindsight they can tell a stuck stretch from
  a short pause; SAIP itself never sees the future.

Moments come from scored ticks only (not away, not locked, not a meeting) and are at least `min_gap_s` apart, so
two moments never show the same stretch. Half are drawn at random from all scored ticks; the other half from ticks
the classifier flagged (score at or above its trigger), because being stuck is rare and a purely random sample
would hold too few stuck moments to measure anything. Each moment records which half it came from, so results can
be reported per half or reweighted to the natural rate.

The classifier uses its `window_input_afk` profile on every day: the terminal hook was installed part-way through
the recording, and one profile for all days keeps the days comparable. Moments whose front app is on the private
list are skipped. Secrets are masked in both texts.

Moments where SAIP itself is on screen anywhere in the seven minutes are skipped too: its dashboard ("SAIP ·
possibly stuck" in a browser tab), its osascript pop-ups, or a terminal running `saip run` / `saip start`. Those
titles are SAIP's own verdict, so a judge (or SAIP's model) would be reading SAIP's guess as evidence, and the
person was testing SAIP rather than working. Editor and terminal windows merely named after the SAIP folder stay.
"""
from __future__ import annotations

import bisect
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from classifier.features import SCORING, compute_features
from classifier.loader import Trace, load_export
from classifier.scorer import load_weights, score_series
from llm.config import DEFAULT_PRIVATE_APPS
from llm.context import build_context
from llm.privacy import is_blocked
from saip.screen import redact

PROFILE = "window_input_afk"
STRIDE_S = 60.0
BEFORE_S = 300.0
AFTER_S = 120.0
RANDOM, FLAGGED = "random", "flagged"
BROWSERS = ("Google Chrome", "Safari", "Firefox", "Arc", "Microsoft Edge", "Brave Browser")


@dataclass
class Moment:
    id: str
    time: float                  # epoch seconds
    local: str                   # local time, for people reading the file
    day: str
    stratum: str                 # RANDOM or FLAGGED
    stuck_score: float
    trigger: float
    front_app: str
    before: str
    after: str


def _front_app(trace: Trace, t: float) -> str | None:
    """The app of the newest window event that started at or before t (window events are sorted by start)."""
    window = trace.streams["window"]
    i = bisect.bisect_right([e["t"] for e in window], t) - 1
    return window[i]["data"].get("app") if i >= 0 else None


def _day_trace(trace: Trace, day: str) -> Trace:
    """The same streams, with `hooks` true only if the terminal hook recorded something that day.

    Without this, a day from before the hook was installed would be summarised as "Terminal: 0 commands", which
    reads as a fact about the person rather than a missing sensor.
    """
    on_day = any(datetime.fromtimestamp(e["t"]).strftime("%Y-%m-%d") == day for e in trace.streams.get("terminal", []))
    return Trace(trace.streams, hooks=on_day)


def _as_after(text: str) -> str:
    """Re-time a summary of the window that ends AFTER_S after the moment so its times count from the moment.

    build_context counts back from the end of its window ("120s ago"); for the after window that would read as
    before the moment. "- 120s ago:" becomes "- +0s:", and "last input 110s ago" becomes "last input 10s after".
    """
    text = text.replace(f"Activity over the last {AFTER_S / 60:.0f} minutes", "Activity in the 2 minutes after the moment", 1)
    text = re.sub(r"^- (\d+)s ago:", lambda m: f"- +{AFTER_S - int(m.group(1)):.0f}s:", text, flags=re.M)
    return re.sub(r"last input (\d+)s ago", lambda m: f"last input {max(0.0, AFTER_S - int(m.group(1))):.0f}s after the moment", text)


def is_saip_window(event: dict) -> bool:
    """True for a window that shows SAIP itself: its pop-ups, its dashboard in a browser, or `saip run`/`start`."""
    app, title = event["data"].get("app") or "", event["data"].get("title") or ""
    if app == "osascript" or re.search(r"osascript|saip (run|start)", title, re.I):
        return True
    return app in BROWSERS and re.match(r"SAIP( ·| - |$)", title) is not None


def _shows_saip(trace: Trace, times: np.ndarray) -> np.ndarray:
    """For each time t: does a SAIP window overlap the stretch a judge reads, [t - BEFORE_S, t + AFTER_S]?"""
    spans = np.array([(e["t"], e["t"] + e.get("duration", 0.0)) for e in trace.streams["window"] if is_saip_window(e)])
    if len(spans) == 0:
        return np.zeros(len(times), dtype=bool)
    return np.array([bool(np.any((spans[:, 0] < t + AFTER_S) & (spans[:, 1] > t - BEFORE_S))) for t in times])


def candidates(trace: Trace, private_apps=DEFAULT_PRIVATE_APPS, stride_s: float = STRIDE_S):
    """Scored ticks on the stride: (times, scores, trigger), without private front apps or SAIP on screen."""
    series = compute_features(trace)
    weights = load_weights(PROFILE)
    score = score_series(series, weights)
    step = max(1, int(stride_s / 5.0))
    idx = np.array([i for i in range(0, len(score), step) if series.pause[i] == SCORING], dtype=int)
    t = series.times[idx]
    starts = [e["t"] for e in trace.streams["window"]]
    front = [trace.streams["window"][j]["data"].get("app") if j >= 0 else None
             for j in (bisect.bisect_right(starts, x) - 1 for x in t)]
    keep = np.array([not is_blocked(app, private_apps) for app in front], dtype=bool) & ~_shows_saip(trace, t)
    return t[keep], score[idx][keep], weights.threshold


def pick(times: np.ndarray, scores: np.ndarray, trigger: float, n: int, seed: int = 7,
         min_gap_s: float = BEFORE_S) -> list[tuple[int, str]]:
    """Up to n indices: half from flagged ticks, half at random, never closer than min_gap_s to each other."""
    rng = np.random.default_rng(seed)
    chosen: list[tuple[int, str]] = []
    taken: list[float] = []

    def draw(pool: np.ndarray, want: int, stratum: str) -> None:
        for i in rng.permutation(pool):
            if want <= 0:
                return
            if all(abs(times[i] - t) >= min_gap_s for t in taken):
                chosen.append((int(i), stratum))
                taken.append(float(times[i]))
                want -= 1

    flagged = np.flatnonzero(scores >= trigger)
    draw(flagged, n // 2, FLAGGED)
    draw(np.arange(len(times)), n - len(chosen), RANDOM)
    return sorted(chosen, key=lambda c: times[c[0]])


def build(trace: Trace, n: int = 300, seed: int = 7, private_apps=DEFAULT_PRIVATE_APPS) -> list[Moment]:
    times, scores, trigger = candidates(trace, private_apps)
    out = []
    for k, (i, stratum) in enumerate(pick(times, scores, trigger, n, seed)):
        t = float(times[i])
        when = datetime.fromtimestamp(t)
        day_trace = _day_trace(trace, when.strftime("%Y-%m-%d"))
        before = build_context(day_trace, t, BEFORE_S, include_titles=True, private_apps=private_apps)
        after = build_context(day_trace, t + AFTER_S, AFTER_S, include_titles=True, private_apps=private_apps)
        after = _as_after(after)
        out.append(Moment(f"m{k + 1:03d}", t, when.strftime("%Y-%m-%d %H:%M:%S"), when.strftime("%Y-%m-%d"),
                          stratum, round(float(scores[i]), 4), trigger, _front_app(trace, t) or "unknown",
                          redact(before), redact(after)))
    return out


def write(moments: list[Moment], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for m in moments:
            f.write(json.dumps(asdict(m)) + "\n")


def read(path: Path) -> list[Moment]:
    return [Moment(**json.loads(x)) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def summary(moments: list[Moment]) -> str:
    days: dict[str, list[Moment]] = {}
    for m in moments:
        days.setdefault(m.day, []).append(m)
    lines = [f"{len(moments)} moments from {len(days)} days "
             f"({sum(m.stratum == FLAGGED for m in moments)} flagged, {sum(m.stratum == RANDOM for m in moments)} random)",
             f"{'day':12s}{'moments':>8s}{'flagged':>8s}{'random':>7s}"]
    for d, ms in sorted(days.items()):
        lines.append(f"{d:12s}{len(ms):8d}{sum(m.stratum == FLAGGED for m in ms):8d}{sum(m.stratum == RANDOM for m in ms):7d}")
    return "\n".join(lines)


def prepare(export: Path, out: Path, n: int = 300, seed: int = 7) -> list[Moment]:
    moments = build(load_export(export), n, seed)
    write(moments, out)
    return moments
