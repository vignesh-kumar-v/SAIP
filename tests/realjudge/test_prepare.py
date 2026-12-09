"""Picking real moments and writing what the judges read."""
from datetime import datetime

import numpy as np

from classifier.loader import Trace
from realjudge import prepare as P

T0 = datetime(2026, 11, 9, 10, 0, 0).timestamp()


def _trace(minutes=40, apps=("Code", "Google Chrome"), terminal_at=None):
    """Someone flipping between two windows every 20 s, typing throughout, never away."""
    window, inp = [], []
    for k in range(minutes * 3):
        t = T0 + 20 * k
        app = apps[k % len(apps)]
        window.append(dict(t=t, duration=20.0, data={"app": app, "title": f"{app} window"}))
    for k in range(minutes * 12):
        inp.append(dict(t=T0 + 5 * k, duration=5.0, data={"presses": 3, "clicks": 1, "scrollX": 0, "scrollY": 0}))
    afk = [dict(t=T0, duration=minutes * 60.0, data={"status": "not-afk"})]
    terminal = [dict(t=terminal_at, duration=1.0, data={"exit_code": 1})] if terminal_at else []
    return Trace({"window": window, "input": inp, "afk": afk, "terminal": terminal, "fs": []}, hooks=bool(terminal))


def test_picks_are_far_apart_and_split_between_flagged_and_random():
    times = T0 + 60.0 * np.arange(200)
    scores = np.where(np.arange(200) % 4 == 0, 0.9, 0.05)
    picks = P.pick(times, scores, trigger=0.5, n=20, min_gap_s=300)
    assert len(picks) == 20
    chosen = sorted(times[i] for i, _ in picks)
    assert min(np.diff(chosen)) >= 300
    assert sum(s == P.FLAGGED for _, s in picks) == 10
    assert all(scores[i] >= 0.5 for i, s in picks if s == P.FLAGGED)


def test_same_seed_gives_same_moments():
    times = T0 + 60.0 * np.arange(100)
    scores = np.linspace(0, 1, 100)
    assert P.pick(times, scores, 0.5, 10, seed=3) == P.pick(times, scores, 0.5, 10, seed=3)


def test_front_app_is_the_window_in_front_at_that_time():
    tr = _trace(minutes=2)
    assert P._front_app(tr, T0 + 5) == "Code"
    assert P._front_app(tr, T0 + 25) == "Google Chrome"
    assert P._front_app(tr, T0 - 10) is None


def test_terminal_counts_only_on_days_the_hook_recorded():
    tr = _trace(minutes=2, terminal_at=T0 + 30)
    assert P._day_trace(tr, "2026-11-09").hooks is True
    assert P._day_trace(tr, "2026-11-08").hooks is False


def test_private_apps_are_never_picked():
    tr = _trace(minutes=40, apps=("Code", "1Password"))
    times, _, _ = P.candidates(tr, private_apps=("1Password",))
    assert len(times) > 0
    assert all(P._front_app(tr, t) == "Code" for t in times)


def test_moments_carry_the_before_and_after_text(tmp_path):
    tr = _trace(minutes=40)
    moments = P.build(tr, n=4)
    assert moments
    m = moments[0]
    assert m.before.startswith("Activity over the last 5 minutes")
    assert m.after.startswith("Activity in the 2 minutes after the moment")
    assert '"Code window"' in m.before                     # titles are on: the judges need them
    path = tmp_path / "moments.jsonl"
    P.write(moments, path)
    assert P.read(path) == moments
    assert "moments from 1 days" in P.summary(moments)


def test_after_window_counts_from_the_moment():
    text = ("Activity over the last 2 minutes (oldest first):\n- 120s ago: Code (editor) for 30s\n"
            "- 90s ago: Terminal (terminal) for 90s\nInput: keys pressed during 50% of the time; last input 15s ago.")
    out = P._as_after(text)
    assert out.startswith("Activity in the 2 minutes after the moment")
    assert "- +0s: Code" in out and "- +30s: Terminal" in out
    assert "last input 105s after the moment" in out


def test_secrets_are_masked():
    tr = _trace(minutes=40, apps=("Code", "sk-abcdefghijklmnopqrstuvwxyz123456 - Terminal"))
    texts = " ".join(m.before + m.after for m in P.build(tr, n=4))
    assert "sk-abcdefghijklmnopqrstuvwxyz123456" not in texts


def test_saip_own_windows_are_recognised():
    win = lambda app, title: {"data": {"app": app, "title": title}}
    assert P.is_saip_window(win("Google Chrome", "SAIP · possibly stuck"))
    assert P.is_saip_window(win("Safari", "SAIP"))
    assert P.is_saip_window(win("osascript", "SAIP found a new git repository"))
    assert P.is_saip_window(win("Terminal", "SAIP — saip run --no-setup --trigger 0 — 124×29"))
    assert P.is_saip_window(win("Terminal", "SAIP — osascript ◂ Python -m saip.typing_monitor — 124×29"))
    assert not P.is_saip_window(win("Code", "SAIP"))                      # coding in the SAIP folder is real work
    assert not P.is_saip_window(win("Terminal", "SAIP — -zsh — 124×29"))
    assert not P.is_saip_window(win("Google Chrome", "SAIPAN travel guide"))


def test_moments_never_show_saip_itself():
    tr = _trace(minutes=60)
    tr.streams["window"].append(dict(t=T0 + 1800, duration=60.0, data={"app": "Google Chrome", "title": "SAIP · possibly stuck"}))
    tr.streams["window"].sort(key=lambda e: e["t"])
    times, _, _ = P.candidates(tr)
    assert len(times) > 0
    assert not any(T0 + 1800 - P.AFTER_S < t < T0 + 1860 + P.BEFORE_S for t in times)
    assert all('possibly stuck' not in m.before + m.after for m in P.build(tr, n=6))
