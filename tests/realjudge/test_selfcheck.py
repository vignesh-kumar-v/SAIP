"""Checking the judges against the person's own labels."""
import csv

import pytest

from realjudge import selfcheck as S
from realjudge.prepare import FLAGGED, RANDOM, Moment


def _moment(i):
    return Moment(f"m{i:03d}", 1_762_700_000.0 + 600 * i, "2026-11-09 10:00:00", "2026-11-09",
                  FLAGGED if i % 2 else RANDOM, 0.5, 0.19, "Code", "before text", "after text")


def _label(i, state, need, accept, votes):
    return {"id": f"m{i:03d}", "state": state, "need_help": need, "would_accept": accept,
            "positive": need and accept, "votes": votes}


def _vote(state, need, accept):
    return {"state": state, "need_help": need, "would_accept": accept, "confidence": "high", "reason": ""}


def test_sample_holds_positives_and_others_but_never_pilot_moments():
    moments = [_moment(i) for i in range(1, 241)]
    labels = [_label(i, "stuck" if i % 10 == 0 else "focused", i % 10 == 0, i % 10 == 0, {}) for i in range(1, 241)]
    labels.append(_label(31, "stuck", True, True, {}))            # m031 is a pilot moment
    sample = S.pick(moments, labels, n=30)
    ids = [m.id for m in sample]
    assert len(ids) == 30 == len(set(ids))
    assert not set(ids) & set(S.PILOT_IDS)
    assert sum(int(i[1:]) % 10 == 0 for i in ids) == 15          # half from the judges' positives
    assert S.pick(moments, labels, n=30) == sample                # same seed, same sample


def test_sheet_round_trip_hides_judges_and_reads_only_filled_rows(tmp_path):
    sample = [_moment(1), _moment(2), _moment(3)]
    md, sheet = tmp_path / "check.md", tmp_path / "check.csv"
    S.write_sheet(sample, md, sheet)
    text = md.read_text()
    assert "before text" in text and "flagged" not in text and "0.5" not in text
    rows = list(csv.DictReader(sheet.open()))
    rows[0].update(your_state="Stuck", need_help="y", would_accept="yes")
    rows[1].update(your_state="focused", need_help="n", would_accept="n")
    with sheet.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=S.FIELDS)
        w.writeheader()
        w.writerows(rows)
    mine = S.read_sheet(sheet)
    assert mine == {"m001": {"state": "stuck", "need_help": True, "would_accept": True, "positive": True},
                    "m002": {"state": "focused", "need_help": False, "would_accept": False, "positive": False}}


def test_score_counts_found_and_false_stuck_per_judge():
    mine = {"m001": {"state": "stuck", "positive": True}, "m002": {"state": "focused", "positive": False},
            "m003": {"state": "focused", "positive": False}}
    labels = [
        _label(1, "stuck", True, True, {"a": _vote("stuck", True, True), "b": _vote("focused", False, False)}),
        _label(2, "focused", False, False, {"a": _vote("stuck", True, True), "b": _vote("focused", False, False)}),
        _label(3, "focused", False, False, {"a": _vote("focused", False, False), "b": _vote("focused", False, False)}),
    ]
    rows = {r["rater"]: r for r in S.score(mine, labels, ("a", "b"))}
    assert rows["majority"]["state_agree"] == 1.0
    assert (rows["a"]["stuck_found"], rows["a"]["stuck_false_alarms"]) == (1, 1)
    assert (rows["b"]["stuck_found"], rows["b"]["you_stuck"]) == (0, 1)
    assert "majority" in S.report(list(rows.values()))


def test_cohen_kappa():
    assert S.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert S.cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.0)


def test_sample_includes_moments_where_only_one_judge_said_stuck():
    moments = [_moment(i) for i in range(1, 101)]
    calm = {"a": _vote("focused", False, False), "b": _vote("focused", False, False)}
    split = {"a": _vote("stuck", True, True), "b": _vote("focused", False, False)}
    labels = [_label(i, "unclear" if i <= 20 else "focused", False, False, split if i <= 20 else calm)
              for i in range(1, 101)]
    labels[0] = _label(1, "stuck", True, True, {"a": _vote("stuck", True, True), "b": _vote("stuck", True, True)})
    ids = [m.id for m in S.pick(moments, labels, n=10)]
    assert "m001" in ids                                          # the majority positive is always in
    assert sum(int(i[1:]) <= 20 for i in ids) == 5                # half the sample from the disputed ones


def test_html_page_carries_the_moments_and_nothing_about_the_judges(tmp_path):
    import json, re
    m = _moment(1)
    m.before = "weird </script> title"
    path = tmp_path / "check.html"
    S.write_html([m, _moment(2)], path)
    html = path.read_text()
    payload = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S).group(1)
    data = json.loads(payload)
    assert [x["id"] for x in data["moments"]] == ["m001", "m002"]
    assert data["moments"][0]["before"] == "weird </script> title"      # escaped, so it cannot end the script
    assert data["fields"] == list(S.FIELDS)
    assert "flagged" not in html and "stuck_score" not in html


def test_rest_holds_every_unlabelled_judged_moment_once():
    moments = [_moment(i) for i in range(1, 51)]
    labels = [_label(i, "focused", False, False, {}) for i in range(1, 46)]     # m046..m050 never judged
    done = {"m001", "m002", "m003"}
    todo = [m.id for m in S.rest(moments, labels, done)]
    expected = {f"m{i:03d}" for i in range(4, 46)} - set(S.PILOT_IDS)
    assert set(todo) == expected and len(todo) == len(expected)
    assert todo != sorted(todo)                                   # shuffled, halves mixed


def test_read_sheets_merges_and_later_sheet_wins(tmp_path):
    def sheet(name, rows):
        p = tmp_path / name
        with p.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=S.FIELDS)
            w.writeheader()
            for r in rows:
                w.writerow({"id": r[0], "when": "", "your_state": r[1], "need_help": r[2], "would_accept": r[3],
                            "notes": ""})
        return p
    a = sheet("a.csv", [("m001", "focused", "n", "n"), ("m002", "stuck", "y", "y")])
    b = sheet("b.csv", [("m002", "focused", "n", "n"), ("m003", "", "", "")])
    got = S.read_sheets([a, b])
    assert set(got) == {"m001", "m002"} and got["m002"]["state"] == "focused"
