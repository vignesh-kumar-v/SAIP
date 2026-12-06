"""Scoring both gates on stored model answers against judge labels."""
from llm.config import GateParams
from realjudge import score as SC
from realjudge.model import ModelRow


def _label(i, day, positive, state, stratum="random", votes=0):
    v = {f"j{k}": {"state": "stuck" if k < votes else state} for k in range(3)}
    return {"id": f"m{i:03d}", "time": 1_762_700_000.0 + 600 * i, "day": day, "stratum": stratum,
            "state": "stuck" if positive else state, "positive": positive, "need_help": positive,
            "would_accept": positive, "votes": v}


def _data():
    labels, rows = [], []
    for i in range(1, 61):
        day = f"2026-11-{4 + i % 4:02d}"
        pos = i % 10 == 0
        labels.append(_label(i, day, pos, "focused" if i % 3 else "distracted", "flagged" if pos else "random",
                             3 if pos else 0))
        rows.append(ModelRow(f"m{i:03d}", "qwen", "default", 0.6 if pos else 0.05, 0.19,
                             0.8 if pos else 0.2, 0.7 if pos else 0.3))
    labels.append(_label(31, "2026-11-05", True, "stuck"))     # m031 is a pilot moment: must be left out
    return labels, rows


def test_rows_drop_pilot_moments_and_map_labels():
    labels, rows = _data()
    out = SC.rows_for_compare(labels, rows)
    assert "m031" not in {r["id"] for r in out}
    assert {r["state"] for r in out} <= {"stuck", "flow", "distracted"}
    assert sum(r["state"] == "stuck" for r in out) == 6


def test_platt_is_fitted_without_the_day_it_scores():
    labels, rows = _data()
    out = SC.rows_for_compare(labels, rows)
    cal = SC.platt_leave_one_day_out(out)
    assert [r["id"] for r in cal] == [r["id"] for r in out]
    assert any(abs(a["p_need_raw"] - b["p_need_raw"]) > 1e-6 for a, b in zip(cal, out))


def test_report_runs_end_to_end():
    labels, rows = _data()
    text = SC.report(labels, rows, GateParams(), n_boot=50,
                     mine={"m010": {"state": "stuck", "positive": True}, "m011": {"state": "focused", "positive": False}})
    assert "PRISM gate, every tick" in text and "SAIP: trigger + state-aware gate" in text
    assert "Platt" in text and "Against your own labels" in text
    assert "classifier stuck score 1.000" in text
