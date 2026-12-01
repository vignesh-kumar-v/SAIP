"""Platt calibration, the switchable prompt, resumable replays, `llm fit` and the trigger scale."""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from llm import compare, prompts
from llm.__main__ import main as llm_main
from llm.assess import assess
from llm.calibration import (apply, auroc, calibrate, describe, fit_calibration, fit_platt, load_temperatures,
                             save_temperatures)
from llm.client import Choice
from llm.config import LLMConfig, Settings
from llm.replay import MockClient, Row, RowWriter, read_rows, run_replay
from llm import proactivebench as pb

ROOT = Path(__file__).resolve().parents[2]


def _timid(n=4000, seed=0):
    """A model that ranks well but says yes far too rarely: a fixed shift of -2.5 in log-odds below the truth."""
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.35
    z_true = np.where(y, 1.0, -1.0) + rng.normal(0, 1.2, n)
    p = 1 / (1 + np.exp(-(z_true - 2.5)))
    return p, y


# ---------------------------------------------------------------------------------------------------- Platt
def test_calibrate_without_bias_is_unchanged():
    for p in (0.01, 0.1, 0.5, 0.9):
        for T in (0.5, 1.0, 3.0):
            assert calibrate(p, T) == pytest.approx(1 / (1 + math.exp(-math.log(p / (1 - p)) / T)))


def test_calibrate_is_stable_for_large_shifts():
    assert calibrate(0.5, 1.0, bias=800) == pytest.approx(1.0)
    assert calibrate(0.5, 1.0, bias=-800) == pytest.approx(0.0)


def test_platt_lifts_a_timid_model_and_keeps_its_ranking():
    p, y = _timid()
    T, b = fit_platt(p, y)
    assert b > 1.5                                             # it learns to move every answer up
    cal = np.array([calibrate(x, T, bias=b) for x in p])
    assert abs(cal.mean() - y.mean()) < 0.03                   # now about as often "yes" as the truth
    assert p.mean() < 0.2                                      # where the raw answers were far too low
    assert auroc(cal, y) == pytest.approx(auroc(p, y))         # same order: only the decisions move


def test_temperature_alone_cannot_fix_the_base_rate_as_well():
    p, y = _timid()
    t_only = fit_calibration(p, p, y, "temperature")
    platt = fit_calibration(p, p, y, "platt")
    gap = lambda temps: abs(np.mean([apply(x, temps, "need") for x in p]) - y.mean())
    assert gap(platt) < gap(t_only)


def test_platt_with_no_usable_ranking_falls_back_to_the_base_rate():
    rng = np.random.default_rng(1)
    y = rng.random(500) < 0.3
    p = np.where(y, 0.2, 0.3) + rng.normal(0, 0.01, 500)      # ranks the wrong way round
    T, b = fit_platt(p, y)
    cal = np.array([calibrate(x, T, bias=b) for x in p])
    assert cal.std() < 0.02 and abs(cal.mean() - y.mean()) < 0.03


def test_platt_needs_both_classes():
    with pytest.raises(ValueError):
        fit_platt([0.1, 0.2], [True, True])


def test_calibration_files_old_and_new(tmp_path):
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"need": 1.8, "accept": 4.1}))
    t = load_temperatures(old)
    assert t == {"need": 1.8, "accept": 4.1} and apply(0.2, t, "need") == pytest.approx(calibrate(0.2, 1.8))
    assert describe(t).startswith("temperature")
    new = tmp_path / "new.json"
    save_temperatures(new, {"method": "platt", "need": 1.2, "need_bias": 1.5, "accept": 2.0, "accept_bias": 0.7})
    t = load_temperatures(new)
    assert t["need_bias"] == 1.5 and t["method"] == "platt" and describe(t).startswith("Platt")
    assert apply(0.2, t, "need") == pytest.approx(calibrate(0.2, 1.2, bias=1.5))


def test_unknown_method_is_an_error():
    with pytest.raises(ValueError):
        fit_calibration([0.1, 0.9], [0.1, 0.9], [0, 1], "isotonic")


# ---------------------------------------------------------------------------------------------------- prompts
def test_default_prompt_is_the_original_and_stuck_adds_the_signs():
    d = prompts.need_messages("ctx")
    assert d[0]["content"] == prompts.SYSTEM and d[1]["content"].endswith(prompts.NEED)
    s = prompts.need_messages("ctx", "stuck")
    assert "stuck" in s[0]["content"] and "Yes or No" in s[0]["content"] and s[1] == d[1]
    assert prompts.accept_messages("ctx", "stuck")[1]["content"].endswith(prompts.ACCEPT)
    with pytest.raises(ValueError):
        prompts.need_messages("ctx", "shouty")


def test_assess_sends_the_configured_prompt():
    seen = []

    class Spy:
        def complete(self, messages, **kw):
            seen.append(messages[0]["content"])
            return [Choice("No", {"No": math.log(0.9), "Yes": math.log(0.1)})]

    assess(Spy(), Settings(llm=LLMConfig(prompt="stuck")), {}, "ctx", 0.5)
    assert seen and all(s == prompts.SYSTEM_STUCK for s in seen)


def test_prompt_setting_is_read_from_private_toml(tmp_path):
    from llm.config import load_settings
    path = tmp_path / "private.toml"
    path.write_text('[llm]\nprompt = "stuck"\n')
    assert load_settings(path).llm.prompt == "stuck"


# ---------------------------------------------------------------------------------------------------- replay
@pytest.fixture(scope="module")
def tiny_data(tmp_path_factory):
    out = tmp_path_factory.mktemp("synthetic")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_dataset.py"), "--users", "2", "--days", "1",
                    "--out", str(out)], check=True, capture_output=True)
    return out


def test_a_resumed_run_equals_one_uninterrupted_run(tiny_data, tmp_path):
    from llm.client import LLMError
    s = Settings()
    whole = run_replay(MockClient(), s, {}, tiny_data, {1, 2}, max_assess=12, all_ticks=True)
    assert len(whole) == 12

    class Drops(MockClient):                                   # the tunnel goes away after 5 ticks
        n = 0

        def complete(self, *a, **kw):
            Drops.n += 1
            if Drops.n > 10:                                   # 2 calls per tick (no re-checks with these answers)
                raise LLMError("connection reset")
            return super().complete(*a, **kw)

    path = tmp_path / "rows.jsonl"
    w = RowWriter(path, append=False)
    with pytest.raises(LLMError):
        run_replay(Drops(), s, {}, tiny_data, {1, 2}, max_assess=12, all_ticks=True, sink=w)
    w.close()
    saved = read_rows(path)
    assert 0 < len(saved) < 12
    w = RowWriter(path, append=True)
    run_replay(MockClient(), s, {}, tiny_data, {1, 2}, max_assess=12, all_ticks=True, skip=len(saved), sink=w)
    w.close()
    assert [r.__dict__ for r in read_rows(path)] == [r.__dict__ for r in whole]


def test_resume_continues_the_same_file_from_the_cli(tiny_data, tmp_path, capsys):
    out = tmp_path / "rows.jsonl"
    base = ["replay", "--mock", "--data", str(tiny_data), "--split", "all", "--all-ticks", "--max-assess", "10",
            "--out", str(out), "--calibration", str(tmp_path / "cal.json")]
    assert llm_main(base) == 0
    full = out.read_text().splitlines()
    out.write_text("\n".join(full[:4]) + "\n")                         # as if the tunnel dropped after 4
    assert llm_main(base) == 2                                          # will not silently overwrite
    assert llm_main(base + ["--resume"]) == 0
    assert out.read_text().splitlines() == full
    assert "4 ticks already saved" in capsys.readouterr().out


def test_resume_refuses_a_file_made_with_another_prompt(tiny_data, tmp_path):
    out = tmp_path / "rows.jsonl"
    base = ["replay", "--mock", "--data", str(tiny_data), "--split", "all", "--all-ticks", "--max-assess", "4",
            "--out", str(out), "--calibration", str(tmp_path / "cal.json")]
    assert llm_main(base) == 0
    assert all(json.loads(x)["prompt"] == "default" for x in out.read_text().splitlines())
    assert llm_main(base + ["--resume", "--prompt", "stuck"]) == 2
    assert llm_main(base + ["--resume", "--titles"]) == 2


def test_titles_flag_reaches_the_model_and_the_rows(tiny_data, tmp_path):
    seen = []

    class Spy(MockClient):
        def complete(self, messages, **kw):
            seen.append(messages[-1]["content"])
            return super().complete(messages, **kw)

    rows = run_replay(Spy(), Settings(llm=LLMConfig(include_titles=True)), {}, tiny_data, {1, 2}, max_assess=6,
                      all_ticks=True)
    assert all(r.titles for r in rows) and any('"' in s for s in seen)


def test_last_input_is_never_negative(tiny_data):
    from llm.replay import sample_ticks
    from llm.context import build_context
    for day, trace, i, _ in sample_ticks(tiny_data, {1, 2}, True, 120, 400, True):
        assert "-" not in build_context(trace, float(day.series.times[i])).split("last input")[-1].split("s ago")[0]


def _rows_file(path, users=(1, 2, 3)):
    rng = np.random.default_rng(0)
    rows = []
    for k in range(300):
        stuck = rng.random() < 0.3
        s = float(np.clip((0.5 if stuck else 0.1) + rng.normal(0, 0.15), 0, 1))
        p = float(1 / (1 + np.exp(-((1.0 if stuck else -1.0) + rng.normal(0, 1) - 2.5))))
        rows.append(Row(users[k % len(users)], 60.0 * k, "stuck" if stuck else "flow", s, p, p * 0.9, "quiet", 0.5,
                        False, 2, 0.19))
    path.write_text("".join(json.dumps(r.__dict__) + "\n" for r in rows))
    return rows


def test_fit_from_saved_rows_and_triggered_only(tmp_path):
    rows_path = tmp_path / "dev.jsonl"
    rows = _rows_file(rows_path)
    every, behind = tmp_path / "every.json", tmp_path / "behind.json"
    assert llm_main(["fit", str(rows_path), "--out", str(every)]) == 0
    assert llm_main(["fit", str(rows_path), "--out", str(behind), "--triggered-only"]) == 0
    a, b = load_temperatures(every), load_temperatures(behind)
    assert a["method"] == "platt" and a["need_bias"] > 0
    assert a != b                                                       # fitted on different ticks
    y = [r.state == "stuck" for r in rows]
    assert abs(np.mean([apply(r.p_need_raw, a, "need") for r in rows]) - np.mean(y)) < 0.03


def test_fit_refuses_test_people(tmp_path):
    from llm.replay import TEST_USERS
    rows_path = tmp_path / "test.jsonl"
    _rows_file(rows_path, users=(min(TEST_USERS),))
    assert llm_main(["fit", str(rows_path), "--out", str(tmp_path / "x.json")]) == 2


# ---------------------------------------------------------------------------------------------------- compare
def test_trigger_scale_lets_more_ticks_reach_the_model(tmp_path):
    rows = [json.loads(x) for x in (lambda p: (_rows_file(p), p.read_text())[1])(tmp_path / "r.jsonl").splitlines()]
    base = compare.Ticks(rows, {})
    lower = compare.Ticks(rows, {}, trigger_scale=0.5)
    assert lower.triggered.sum() > base.triggered.sum()
    assert (lower.triggered | ~base.triggered).all()                    # a lower trigger only ever adds ticks
    text = compare.report(rows, Settings().gate, {}, n_boot=50, trigger_scale=0.5)
    assert "0.5 x the classifier" in text and "matched recall, 95% interval" in text


def test_compare_warns_when_prompts_are_mixed():
    a = {"user": 1, "t": 0.0, "state": "stuck", "stuck_score": 0.5, "p_need_raw": 0.3, "p_accept_raw": 0.3,
         "action": "quiet", "tau": 0.5, "resampled": False, "calls": 2, "theta": 0.19}
    rows = [dict(a), dict(a, state="flow", prompt="stuck")]
    assert "mix answers to different prompts or title settings" in compare.report(rows, Settings().gate, {}, n_boot=0)


# ---------------------------------------------------------------------------------------------------- ProactiveBench
def test_proactivebench_report_with_platt_and_prompt_recorded(tmp_path):
    rng = np.random.default_rng(2)
    rows = []
    for i in range(120):
        y = bool(rng.random() < 0.5)
        p = float(1 / (1 + np.exp(-((1.0 if y else -1.0) + rng.normal(0, 1) - 2.5))))
        rows.append({"set": "reward", "id": f"r{i}", "group": f"fold{i % 6}", "origin": "recorded",
                     "category": "code", "label": y, "p_need_raw": p, "p_accept_raw": p, "prompt": "stuck"})
    text = pb.report(rows, Settings().gate, n_boot=0, method="platt")
    assert "calibration (platt)" in text and "b_need" in text and "prompt: stuck" in text


def test_proactivebench_run_keeps_one_prompt_per_file(tmp_path):
    out = tmp_path / "pb.jsonl"
    items = [{"set": "reward", "id": "r0", "group": "fold0", "origin": "recorded", "category": "c", "label": True,
              "context": "1m ago: The user opens a file."}]
    pb.run(MockClient(), items, out, progress=lambda *_: None, prompt="stuck")
    assert json.loads(out.read_text())["prompt"] == "stuck"
    with pytest.raises(ValueError):
        pb.run(MockClient(), items, out, progress=lambda *_: None, prompt="default")


def test_platt_stays_finite_when_the_answers_separate_the_classes():
    p = np.array([0.1] * 40 + [0.3] * 10)              # a few distinct answers that split the labels perfectly
    y = np.array([False] * 40 + [True] * 10)
    T, b = fit_platt(p, y)
    assert np.isfinite(T) and np.isfinite(b) and abs(b) < 50
    cal = [calibrate(x, T, bias=b) for x in p]
    assert max(cal[:40]) < 0.2 and min(cal[40:]) > 0.8


# ---------------------------------------------------------------------------------------------------- fused
from llm.calibration import fit_fused


def _two_signals(n=3000, seed=3):
    """The model and the classifier each see part of the truth; together they see more."""
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.1
    s = np.clip(np.where(y, 0.45, 0.15) + rng.normal(0, 0.15, n), 0, 1)
    z = np.where(y, 0.5, -1.0) + rng.normal(0, 1.0, n) - 1.5
    return 1 / (1 + np.exp(-z)), s, y


def test_fused_ranks_better_than_either_signal_alone():
    p, s, y = _two_signals()
    w = fit_fused(p, s, y)
    assert w[1] > 0                                             # a higher stuck score raises the probability
    t = {"need_fused": w, "accept_fused": w}
    fused = [apply(pi, t, "need", s=si) for pi, si in zip(p, s)]
    assert auroc(fused, y) > max(auroc(p, y), auroc(s, y)) + 0.02
    assert abs(np.mean(fused) - y.mean()) < 0.02


def test_fused_needs_the_stuck_score_and_round_trips(tmp_path):
    p, s, y = _two_signals(500)
    t = fit_calibration(p, p, y, "fused", s=s)
    with pytest.raises(ValueError):
        apply(0.2, t, "need")
    with pytest.raises(ValueError):
        fit_calibration(p, p, y, "fused")
    path = tmp_path / "fused.json"
    save_temperatures(path, t)
    back = load_temperatures(path)
    assert back["need_fused"] == pytest.approx(t["need_fused"]) and describe(back).startswith("fused")
    assert apply(0.2, back, "need", s=0.4) == pytest.approx(apply(0.2, t, "need", s=0.4))


def test_assess_passes_the_stuck_score_to_a_fused_calibration():
    class Fixed:
        def complete(self, messages, **kw):
            return [Choice("No", {"No": math.log(0.8), "Yes": math.log(0.2)})]
    t = {"need_fused": [1.0, 4.0, 0.0], "accept_fused": [1.0, 4.0, 0.0]}
    low = assess(Fixed(), Settings(), t, "ctx", 0.0).decision.p_need
    high = assess(Fixed(), Settings(), t, "ctx", 0.9).decision.p_need
    assert high > low + 0.3


def test_compare_reports_the_fused_section(tmp_path):
    rows_path = tmp_path / "dev.jsonl"
    _rows_file(rows_path)
    fused = tmp_path / "fused.json"
    assert llm_main(["fit", str(rows_path), "--out", str(fused), "--method", "fused"]) == 0
    rows = [json.loads(x) for x in rows_path.read_text().splitlines()]
    text = compare.report(rows, Settings().gate, {}, n_boot=50, fused_temps=load_temperatures(fused))
    assert "4. SAIP with the stuck score fused" in text and "matched recall 80%" in text
    assert "SAIP fused minus PRISM" in text
    assert compare.main([str(rows_path), "--bootstrap", "0", "--calibration", str(tmp_path / "none.json"),
                         "--fused-calibration", str(tmp_path / "missing.json")]) == 2


def test_fresh_people_are_never_used_for_fitting(tmp_path):
    from llm.replay import FRESH_USERS, TEST_USERS, DEV_USERS
    assert not set(FRESH_USERS) & (set(TEST_USERS) | set(DEV_USERS))
    rows_path = tmp_path / "fresh.jsonl"
    _rows_file(rows_path, users=FRESH_USERS[:2])
    assert llm_main(["fit", str(rows_path), "--out", str(tmp_path / "x.json"), "--method", "fused"]) == 2
    assert llm_main(["replay", "--mock", "--split", "fresh", "--fit", "--calibration", str(tmp_path / "c.json")]) == 2
