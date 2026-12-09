"""Asking SAIP's model about each moment, with a fake endpoint."""
import math

from llm.client import Choice, LLMError
from realjudge import model as M
from realjudge.prepare import RANDOM, Moment


def _moment(i):
    return Moment(f"m{i:03d}", 1_762_700_000.0 + 600 * i, "2026-11-09 10:00:00", "2026-11-09", RANDOM, 0.3, 0.19,
                  "Code", f"BEFORE {i}", "AFTER TEXT")


class Fake:
    def __init__(self, fail_first=0):
        self.seen, self.fail = [], fail_first

    def complete(self, messages, *, max_tokens=1, temperature=0.0, logprobs=False, top_logprobs=10, n=1):
        if self.fail:
            self.fail -= 1
            raise LLMError("down")
        self.seen.append(messages[-1]["content"])
        return [Choice("Yes", {"Yes": math.log(0.8), "No": math.log(0.2)})]


def test_model_sees_only_the_before_text_and_rows_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(M.time, "sleep", lambda s: None)
    out = tmp_path / "model.jsonl"
    fake = Fake(fail_first=1)
    rows = M.run(fake, [_moment(1), _moment(2)], out, "qwen", log=lambda s: None)
    assert [r.id for r in rows] == ["m001", "m002"]
    assert abs(rows[0].p_need_raw - 0.8) < 1e-6 and rows[0].trigger == 0.19
    assert all("AFTER TEXT" not in text for text in fake.seen)
    assert any("BEFORE 1" in text for text in fake.seen)
    calls = len(fake.seen)
    M.run(fake, [_moment(1), _moment(2)], out, "qwen", log=lambda s: None)
    assert len(fake.seen) == calls                                       # nothing asked twice
    M.run(fake, [_moment(1)], out, "other-model", log=lambda s: None)
    assert len(fake.seen) == calls + 2                                   # a different model is asked afresh
