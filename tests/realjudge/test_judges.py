"""Judge prompt, answer parsing, vote combining and resuming, with fake judges (no model is called)."""
import json

import pytest

from realjudge import judges as J
from realjudge.prepare import FLAGGED, RANDOM, Moment


def _moment(i, stratum=RANDOM, score=0.05):
    return Moment(f"m{i:03d}", 1_762_700_000.0 + 600 * i, "2026-11-09 10:00:00", "2026-11-09", stratum, score, 0.19,
                  "Code", "Activity over the last 5 minutes (oldest first):\n- 300s ago: Code (editor) for 300s",
                  "Activity in the 2 minutes after the moment (oldest first):\n- +0s: Code (editor) for 120s")


def _reply(state="stuck", need=True, accept=True):
    return json.dumps({"state": state, "need_help": need, "would_accept": accept, "confidence": "high", "reason": "x"})


def test_prompt_never_shows_the_stratum_or_the_score():
    m = _moment(1, FLAGGED, 0.8765)
    text = J.prompt(m)
    assert "Monday 2026-11-09 10:00" in text
    assert m.before in text and m.after in text
    for leak in ("flagged", "0.8765", "0.19", "stuck_score", "trigger"):
        assert leak not in text and leak not in J.SYSTEM.replace("stuck:", "")


def test_parse_takes_the_first_json_object_and_checks_it():
    v = J.parse('Here you go:\n```json\n' + _reply("Focused", False, False) + '\n```')
    assert (v.state, v.need_help, v.would_accept, v.confidence) == ("focused", False, False, "high")
    with pytest.raises(ValueError):
        J.parse('{"state": "confused", "need_help": true, "would_accept": true}')
    with pytest.raises(ValueError):
        J.parse('{"state": "stuck", "need_help": "yes", "would_accept": true}')
    with pytest.raises(ValueError):
        J.parse("no json here")


def test_majority_needs_more_than_half():
    assert J._majority([True, True, False]) is True
    assert J._majority([True, False]) is None
    assert J._majority(["stuck", "focused", "break"]) is None


def test_positive_is_the_majority_of_need_and_accept_per_judge():
    m = _moment(1)
    rows = [
        {"id": "m001", "judge": "a", "ok": True, "prompt": J.PROMPT_VERSION, **json.loads(_reply("stuck", True, False))},
        {"id": "m001", "judge": "b", "ok": True, "prompt": J.PROMPT_VERSION, **json.loads(_reply("stuck", False, True))},
        {"id": "m001", "judge": "c", "ok": True, "prompt": J.PROMPT_VERSION, **json.loads(_reply("stuck", True, True))},
    ]
    (label,) = J.combine([m], rows, judges=("a", "b", "c"))
    assert label["need_help"] and label["would_accept"]       # each has 2 of 3 votes
    assert not label["positive"]                              # but only one judge said both
    assert label["state"] == "stuck" and label["n_judges"] == 3 and not label["unanimous"]


def test_failed_answers_are_ignored_when_combining():
    rows = [{"id": "m001", "judge": "a", "ok": False, "prompt": J.PROMPT_VERSION, "error": "quota"},
            {"id": "m001", "judge": "b", "ok": True, "prompt": J.PROMPT_VERSION, **json.loads(_reply("break", False, False))}]
    (label,) = J.combine([_moment(1)], rows, judges=("a", "b"))
    assert label["n_judges"] == 1 and label["state"] == "break"


def test_fleiss_kappa_known_values():
    assert J.fleiss_kappa([[3, 0], [0, 3], [3, 0], [0, 3]]) == pytest.approx(1.0)
    # Fleiss (1971) worked example from Wikipedia: 10 items, 14 raters, 5 categories -> 0.210
    table = [[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
             [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]]
    assert J.fleiss_kappa(table) == pytest.approx(0.210, abs=1e-3)


def test_run_resumes_and_retries_bad_replies(tmp_path, monkeypatch):
    monkeypatch.setattr(J.time, "sleep", lambda s: None)
    out = tmp_path / "judgments.jsonl"
    moments = [_moment(1), _moment(2)]
    calls = {"good": 0, "flaky": 0}

    def good(text):
        calls["good"] += 1
        return _reply(), {"input": 100, "output": 10}

    replies = iter(["not json", _reply("focused", False, False), _reply("focused", False, False)])

    def flaky(text):
        calls["flaky"] += 1
        return next(replies), {"input": 100, "output": 10}

    J.run(moments, {"good": good, "flaky": flaky}, out, workers=1, log=lambda s: None)
    rows = J.read_judgments(out)
    assert len(rows) == 4 and all(r["ok"] for r in rows)
    assert calls == {"good": 2, "flaky": 3}                    # one bad reply was retried

    J.run(moments, {"good": good, "flaky": flaky}, out, workers=1, log=lambda s: None)
    assert calls == {"good": 2, "flaky": 3}                    # nothing asked twice
    assert J.usage(rows)["good"] == {"answers": 2, "input": 200, "output": 20}

    labels = J.combine(moments, rows, judges=("good", "flaky"))
    assert [x["state"] for x in labels] == ["unclear", "unclear"]   # 1 vs 1 is a tie
    assert "2 moments labelled" in J.report(labels, judges=("good", "flaky"))


def test_a_judge_that_keeps_failing_is_recorded_and_retried_next_run(tmp_path, monkeypatch):
    monkeypatch.setattr(J.time, "sleep", lambda s: None)
    out = tmp_path / "judgments.jsonl"

    def down(text):
        raise RuntimeError("503")

    J.run([_moment(1)], {"down": down}, out, workers=1, log=lambda s: None)
    (row,) = J.read_judgments(out)
    assert not row["ok"] and "503" in row["error"]
    assert J.done_pairs(J.read_judgments(out)) == set()


def test_unknown_judge_is_refused():
    with pytest.raises(ValueError):
        J.make_judge("gpt-x")


def test_answers_to_older_instructions_are_asked_again_and_never_combined(tmp_path, monkeypatch):
    monkeypatch.setattr(J.time, "sleep", lambda s: None)
    out = tmp_path / "judgments.jsonl"
    old = {"id": "m001", "judge": "a", "prompt": "oldoldol", "ok": True, **json.loads(_reply("stuck", True, True))}
    out.write_text(json.dumps(old) + "\n")
    assert J.combine([_moment(1)], [old], judges=("a",)) == []
    J.run([_moment(1)], {"a": lambda text: (_reply("focused", False, False), {})}, out, workers=1, log=lambda s: None)
    (label,) = J.combine([_moment(1)], J.read_judgments(out), judges=("a",))
    assert label["state"] == "focused"


def test_stuck_definition_says_ai_chat_back_and_forth_is_normal():
    assert "not circling" in J.SYSTEM and "AI chat assistant" in J.SYSTEM
