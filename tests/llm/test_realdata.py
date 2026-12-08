"""Real days: the importer, the labels format, and that a real day scores exactly like the same synthetic day."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from classifier.evaluate import load_day
from llm import compare
from llm.__main__ import main as llm_main
from llm.config import Settings
from realdata.__main__ import main as realdata_main
from realdata.importer import MIN_ACTIVE_HOURS, import_person, load_labels

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    out = tmp_path_factory.mktemp("syn")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_dataset.py"), "--users", "1", "--days", "2",
                    "--out", str(out)], check=True, capture_output=True)
    return out


def _as_real(synth: Path, tmp: Path, reviewed=(True, True), drop_input=False):
    """Two synthetic days merged into one export, as a real multi-day export is, with their labels in the page's
    format (synthetic flow -> focused; neutral and distracted are left unmarked)."""
    merged, days = {"buckets": {}}, {}
    for day in ("day01", "day02"):
        d = synth / "user01" / day
        for bid, b in json.loads((d / "aw-export.json").read_text(encoding="utf-8"))["buckets"].items():
            if drop_input and b["type"] == "os.hid.input":
                continue
            merged["buckets"].setdefault(bid, {k: v for k, v in b.items() if k != "events"} | {"events": []})
            merged["buckets"][bid]["events"] += b["events"]
        man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        ivs = [{"start": x["start"], "end": x["end"], "state": "stuck" if x["state"] == "stuck" else "focused"}
               for x in map(json.loads, (d / "labels.jsonl").read_text(encoding="utf-8").splitlines())
               if x["state"] in ("stuck", "flow")]
        days[man["date"]] = {"reviewed": reviewed[len(days)], "intervals": ivs}
    tz = int(json.loads((synth / "user01" / "day01" / "manifest.json").read_text(encoding="utf-8"))["tz_offset_h"] * 60)
    exp, lab = tmp / "aw-buckets-export.json", tmp / "saip-labels-P1.json"
    exp.write_text(json.dumps(merged), encoding="utf-8")
    lab.write_text(json.dumps({"format": "saip-labels/1", "participant": "P1", "tz_offset_min": tz, "created": "x",
                               "days": days}), encoding="utf-8")
    return exp, lab


def test_an_imported_day_scores_exactly_like_the_synthetic_day(synth, tmp_path):
    exp, lab = _as_real(synth, tmp_path)
    days = import_person(exp, lab, tmp_path / "real")
    assert len(days) == 2 and all(not d.excluded for d in days)
    index = json.loads((tmp_path / "real" / "index.json").read_text(encoding="utf-8"))
    assert [r["user"] for r in index] == [101, 101]
    for k, rec in enumerate(index, 1):
        a, _ = load_day(synth / "user01" / f"day0{k}", 1, True, 60.0)
        b, _ = load_day(tmp_path / "real" / rec["path"], 101, True, 60.0)
        assert np.array_equal(a.series.times, b.series.times)
        assert np.array_equal(a.score, b.score)
        expect = np.where(np.isin(a.state, ["stuck", "flow"]), a.state, "none")
        assert (expect == b.state).all()


def test_only_reviewed_days_are_imported(synth, tmp_path):
    exp, lab = _as_real(synth, tmp_path, reviewed=(True, False))
    assert len(import_person(exp, lab, tmp_path / "real")) == 1
    exp, lab = _as_real(synth, tmp_path, reviewed=(False, False))
    with pytest.raises(ValueError, match="reviewed"):
        import_person(exp, lab, tmp_path / "real2")


def test_missing_typing_data_is_a_clear_error(synth, tmp_path):
    exp, lab = _as_real(synth, tmp_path, drop_input=True)
    with pytest.raises(ValueError, match="aw-watcher-input"):
        import_person(exp, lab, tmp_path / "real")


def test_redaction_and_dropping_titles(synth, tmp_path):
    exp, lab = _as_real(synth, tmp_path)
    days = import_person(exp, lab, tmp_path / "a", redact_words=["github"])
    assert sum(d.redacted for d in days) > 0
    rel = json.loads((tmp_path / "a" / "index.json").read_text(encoding="utf-8"))[0]["path"]
    win = [b for b in json.loads((tmp_path / "a" / rel / "aw-export.json").read_text(encoding="utf-8"))["buckets"].values()
           if b["type"] == "currentwindow"][0]["events"]
    assert not any("github" in (e["data"].get("title", "") + e["data"].get("url", "")).lower() for e in win)
    import_person(exp, lab, tmp_path / "b", strip_titles=True)
    win = [b for b in json.loads((tmp_path / "b" / rel / "aw-export.json").read_text(encoding="utf-8"))["buckets"].values()
           if b["type"] == "currentwindow"][0]["events"]
    assert all(e["data"].get("title", "") == "" and "url" not in e["data"] for e in win)


def test_short_days_are_excluded_and_skipped(synth, tmp_path):
    exp, lab = _as_real(synth, tmp_path)
    data = json.loads(exp.read_text(encoding="utf-8"))
    for b in data["buckets"].values():                  # keep only the first hour of afk "not-afk" time
        if b["type"] == "afkstatus":
            b["events"] = [dict(e, data={"status": "afk"}) for e in b["events"]]
    exp.write_text(json.dumps(data), encoding="utf-8")
    days = import_person(exp, lab, tmp_path / "real")
    assert all(d.excluded for d in days) and MIN_ACTIVE_HOURS > 0
    assert all(r.get("excluded") for r in json.loads((tmp_path / "real" / "index.json").read_text(encoding="utf-8")))


def test_bad_labels_files_are_refused(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"format": "other"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_labels(p)
    p.write_text(json.dumps({"format": "saip-labels/1", "days": {"2026-12-06": {"intervals": [
        {"start": "2026-12-06T10:00:00Z", "end": "2026-12-06T09:00:00Z", "state": "stuck"}]}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="ends before"):
        load_labels(p)


def test_participants_get_stable_ids_and_reimport_replaces(synth, tmp_path):
    exp, lab = _as_real(synth, tmp_path)
    import_person(exp, lab, tmp_path / "real", participant="P1")
    import_person(exp, lab, tmp_path / "real", participant="P2")
    import_person(exp, lab, tmp_path / "real", participant="P1")
    index = json.loads((tmp_path / "real" / "index.json").read_text(encoding="utf-8"))
    assert sorted({(r["participant"], r["user"]) for r in index}) == [("P1", 101), ("P2", 102)]
    assert len(index) == 4


def test_real_people_are_only_ever_scored(synth, tmp_path):
    exp, lab = _as_real(synth, tmp_path)
    assert realdata_main(["import", "--export", str(exp), "--labels", str(lab), "--out", str(tmp_path / "real")]) == 0
    assert realdata_main(["summary", "--data", str(tmp_path / "real")]) == 0
    rows = tmp_path / "rows.jsonl"
    base = ["replay", "--mock", "--data", str(tmp_path / "real"), "--split", "real", "--all-ticks", "--stride", "600",
            "--max-assess", "40", "--calibration", str(tmp_path / "c.json")]
    assert llm_main(base + ["--out", str(rows)]) == 0
    got = [json.loads(x) for x in rows.read_text(encoding="utf-8").splitlines()]
    assert len(got) == 40 and {r["user"] for r in got} == {101}
    assert llm_main(["fit", str(rows), "--out", str(tmp_path / "x.json")]) == 2
    assert llm_main(base + ["--fit"]) == 2


def test_block_resampling_and_classifier_baseline(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for k in range(600):
        stuck = rng.random() < 0.2
        s = float(np.clip((0.5 if stuck else 0.15) + rng.normal(0, 0.15), 0, 1))
        p = float(1 / (1 + np.exp(-((1.0 if stuck else -1.0) + rng.normal(0, 1)))))
        rows.append({"user": 101, "t": 60.0 * k, "state": "stuck" if stuck else ("flow" if k % 2 else "none"),
                     "stuck_score": s, "p_need_raw": p, "p_accept_raw": p, "action": "quiet", "tau": 0.5,
                     "resampled": False, "calls": 2, "theta": 0.19})
    fused = {"need_fused": [1.0, 3.0, -2.0], "accept_fused": [1.0, 3.0, -2.0]}
    text = compare.report(rows, Settings().gate, {}, n_boot=50, fused_temps=fused, block_minutes=30)
    assert "resampled as 20 30-minute blocks" in text and "over resampled 30-minute blocks" in text
    assert "classifier alone (s>=" in text and "SAIP fused minus the classifier alone" in text
    assert len(np.unique(compare.Ticks(rows, {}, block_minutes=30).day)) == 20


def test_dates_option_and_label_delay(synth, tmp_path):
    exp, lab = _as_real(synth, tmp_path)
    data = json.loads(lab.read_text(encoding="utf-8"))
    first, second = sorted(data["days"])
    data["created"] = f"{second}T20:00:00+00:00"                  # saved on the evening of the second day
    lab.write_text(json.dumps(data), encoding="utf-8")
    days = import_person(exp, lab, tmp_path / "main", dates=[first])
    assert [d.date for d in days] == [first] and days[0].delay_days is not None and days[0].delay_days > 0
    rel = json.loads((tmp_path / "main" / "index.json").read_text(encoding="utf-8"))[0]["path"]
    assert json.loads((tmp_path / "main" / rel / "manifest.json").read_text(encoding="utf-8"))["label_delay_days"] > 0
    with pytest.raises(ValueError, match="not labelled"):
        import_person(exp, lab, tmp_path / "x", dates=["2020-01-01"])


def test_saip_own_windows_are_always_blanked(synth, tmp_path):
    exp, lab = _as_real(synth, tmp_path)
    data = json.loads(exp.read_text(encoding="utf-8"))
    win = next(b for b in data["buckets"].values() if b["type"] == "currentwindow")
    win["events"][0]["data"]["title"] = "SAIP · possibly stuck"
    exp.write_text(json.dumps(data), encoding="utf-8")
    import_person(exp, lab, tmp_path / "real")
    for rec in json.loads((tmp_path / "real" / "index.json").read_text(encoding="utf-8")):
        evs = next(b for b in json.loads((tmp_path / "real" / rec["path"] / "aw-export.json").read_text(
            encoding="utf-8"))["buckets"].values() if b["type"] == "currentwindow")["events"]
        assert not any("SAIP" in e["data"].get("title", "") for e in evs)


def test_diagnostics_script_runs_on_imported_days(synth, tmp_path):
    exp, lab = _as_real(synth, tmp_path)
    import_person(exp, lab, tmp_path / "real")
    rows = tmp_path / "rows.jsonl"
    assert llm_main(["replay", "--mock", "--data", str(tmp_path / "real"), "--split", "real", "--all-ticks",
                     "--stride", "300", "--max-assess", "200", "--calibration", str(tmp_path / "c.json"),
                     "--out", str(rows)]) == 0
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"need": 1.0, "accept": 1.0, "need_fused": [1.0, 3.0, -2.0],
                               "accept_fused": [1.0, 3.0, -2.0]}), encoding="utf-8")
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "real_diagnostics.py"), str(rows), "--data",
                          str(tmp_path / "real"), "--every", str(tmp_path / "c.json"), "--fused", str(cal)],
                         capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 0, out.stderr
    for part in ("1. Ranking", "2. Where the stuck time was", "3. Coarse labels", "4. Same speaking budget"):
        assert part in out.stdout
    titles = [e["data"].get("title", "") for b in json.loads(exp.read_text(encoding="utf-8"))["buckets"].values()
              if b["type"] == "currentwindow" for e in b["events"][:50]]
    assert not any(t and t in out.stdout for t in titles if len(t) > 12)      # never prints a window title
