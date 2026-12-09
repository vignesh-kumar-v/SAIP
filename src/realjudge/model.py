"""Step 3: ask SAIP's own model about every moment, exactly as SAIP would at that moment.

For each moment the model gets the `before` text (the same five-minute summary SAIP builds, window titles on) and
answers SAIP's two probes: "does this person need help?" and "would they accept an offer?". Only the raw
probabilities are stored. Calibration and both gates (SAIP's state-aware gate behind its trigger, and PRISM's
fixed-cost gate on every moment) are applied afterwards in step 4, so they can be compared on the same answers
without asking the model again.

The model never sees the `after` text, the judges' labels or which half of the sample a moment came from. It does
see the window titles, as SAIP does in use. Typed text and screen text are not part of the ActivityWatch export, so
they are left out here (the same as `python -m llm replay`).

Rows are appended as they arrive, so a dropped connection loses nothing; a rerun skips moments already answered
with the same model and prompt.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from llm import prompts
from llm.client import ChatClient, LLMError
from llm.confidence import probe

from .prepare import Moment


@dataclass
class ModelRow:
    id: str
    model: str
    prompt: str
    stuck_score: float
    trigger: float
    p_need_raw: float
    p_accept_raw: float


def ask(client: ChatClient, m: Moment, model: str, variant: str = "default") -> ModelRow:
    return ModelRow(m.id, model, variant, m.stuck_score, m.trigger,
                    probe(client, prompts.need_messages(m.before, variant)),
                    probe(client, prompts.accept_messages(m.before, variant)))


def read_rows(path: Path) -> list[ModelRow]:
    if not path.exists():
        return []
    return [ModelRow(**json.loads(x)) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def run(client: ChatClient, moments: list[Moment], out: Path, model: str, variant: str = "default",
        tries: int = 4, wait_s: float = 5.0, log: Callable[[str], None] = print) -> list[ModelRow]:
    have = {r.id for r in read_rows(out) if r.model == model and r.prompt == variant}
    todo = [m for m in moments if m.id not in have]
    log(f"{len(todo)} moments to ask ({len(have)} already in {out})")
    out.parent.mkdir(parents=True, exist_ok=True)
    new = []
    with out.open("a", encoding="utf-8") as f:
        for n, m in enumerate(todo, 1):
            for k in range(tries):
                try:
                    row = ask(client, m, model, variant)
                    break
                except LLMError as e:
                    if k + 1 == tries:
                        raise
                    log(f"  {m.id}: {e}; retrying")
                    time.sleep(wait_s * 2 ** k)
            f.write(json.dumps(asdict(row)) + "\n")
            f.flush()
            new.append(row)
            if n % 10 == 0 or n == len(todo):
                log(f"[{n}/{len(todo)}] {m.id}: p_need {row.p_need_raw:.2f}, p_accept {row.p_accept_raw:.2f}")
    return new
