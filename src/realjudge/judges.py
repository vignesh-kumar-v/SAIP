"""Step 2: three LLM judges label each moment; their votes are combined by majority (PRISM's way of labelling).

Each judge reads the moment's local time, the five minutes before it (what SAIP saw) and the two minutes after it
(hindsight SAIP never has). It is never told which half of the sample the moment came from or what the stuck score
was, so its label cannot lean on the classifier being scored. It answers:

* state: stuck, focused, distracted, break or other
* need_help: would a short, well-timed offer of help be useful at that moment
* would_accept: would this person likely accept such an offer rather than dismiss it

As in PRISM, a moment is a positive (the assistant should speak) when a majority of judges say need_help AND
would_accept. Answers are appended to a JSONL file as they arrive; a rerun skips (moment, judge) pairs that already
have a valid answer, so an interrupted run resumes where it stopped.

Judges run on Vertex AI: Gemini through the Google GenAI SDK, open models Google hosts (DeepSeek and others)
through the OpenAI SDK, and Claude through the Anthropic Vertex SDK.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from .prepare import Moment

PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "")     # your Google Cloud project (or pass --project)
LOCATION = "global"
JUDGES = ("gemini-4-argon", "gemini-4-hydrogen", "openai/gpt-oss-120b-maas")
STATES = ("stuck", "focused", "distracted", "break", "other")
CONFIDENCE = ("low", "medium", "high")

SYSTEM = """You label moments from one person's computer activity for a study of when a desktop assistant should \
offer help. The assistant watches which windows are in front, keyboard and mouse activity and, on some days, \
terminal commands. It may pop up a short offer such as "Looks like you might be stuck on X. Want a hand?".

You get a summary of the five minutes before the moment and the two minutes after it. Judge the person AT the \
moment, using the minutes after only as hindsight (for example, to tell a short pause from a long struggle).

States:
- stuck: for about two minutes or more the person has been trying to make progress and is not: repeating \
attempts, searching for a fix, circling between the same windows, repeated failing commands, or unsure what to \
do next. Switching back and forth between an AI chat assistant (such as Claude) and an editor, document, \
spreadsheet or browser page is this person's normal way of working, not circling. Call it stuck only when there \
are signs of no progress, such as the same few windows for minutes with little typing, repeated failing \
commands, or searching for the same fix again and again.
- focused: making steady progress on a task; an interruption would cost them.
- distracted: off-task (entertainment, social media, unrelated browsing) rather than working.
- break: away from the computer or idle.
- other: routine activity that fits none of the above (light reading, checking mail, music in the background \
of normal work).

Notes on the summary: window titles are shown in quotes. "keys pressed during N% of the time" counts typing only; \
mouse use is not in that number. "Terminal and commits: not monitored" means that sensor was off that day, not \
that the person did not use a terminal. Some text may be masked as [REDACTED].

Reply with one JSON object and nothing else:
{"state": "stuck|focused|distracted|break|other", "need_help": true|false, "would_accept": true|false, \
"confidence": "low|medium|high", "reason": "one or two sentences"}"""

QUESTIONS = """Questions, about the person at the moment:
1. state: which state are they in?
2. need_help: would a short, well-timed offer of help be useful to them right now?
3. would_accept: if that offer popped up right now, would they likely accept it rather than dismiss it? Answer \
this even when need_help is false (a focused or distracted person usually dismisses).
4. confidence: how sure are you, given only this summary?"""

# The judge instructions changed once, after a 5-moment pilot: two judges called ordinary back-and-forth between
# Claude and an editor "circling", and the person confirmed they were not stuck at any of those moments. Every
# answer records the version of the instructions it was given, and only answers for the current version are
# reused or combined, so answers to different instructions never mix.
PROMPT_VERSION = hashlib.sha1((SYSTEM + QUESTIONS).encode()).hexdigest()[:8]


def prompt(m: Moment) -> str:
    """What a judge reads for one moment. Never the stratum or the stuck score."""
    when = datetime.strptime(m.local, "%Y-%m-%d %H:%M:%S").strftime("%A %Y-%m-%d %H:%M")
    return f"The moment: {when} (local time).\n\nBEFORE THE MOMENT\n{m.before}\n\nAFTER THE MOMENT\n{m.after}\n\n{QUESTIONS}"


@dataclass
class Verdict:
    state: str
    need_help: bool
    would_accept: bool
    confidence: str
    reason: str


def parse(text: str) -> Verdict:
    """The first JSON object in a reply, checked against the answer format. Raises ValueError if it does not fit."""
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in reply")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    state = str(obj.get("state", "")).strip().lower()
    if state not in STATES:
        raise ValueError(f"bad state {state!r}")
    for key in ("need_help", "would_accept"):
        if not isinstance(obj.get(key), bool):
            raise ValueError(f"{key} is not true/false")
    conf = str(obj.get("confidence", "medium")).strip().lower()
    return Verdict(state, obj["need_help"], obj["would_accept"], conf if conf in CONFIDENCE else "medium",
                   str(obj.get("reason", "")).strip())


# ---- calling the judges --------------------------------------------------------------------------------------

Ask = Callable[[str], tuple[str, dict]]          # prompt -> (reply text, token usage)


def gemini_judge(model: str, project: str = PROJECT, location: str = LOCATION, thinking_level: str | None = None) -> Ask:
    from google import genai
    from google.genai import types

    client = genai.Client(vertexai=True, project=project, location=location)
    schema = {
        "type": "OBJECT",
        "properties": {
            "state": {"type": "STRING", "enum": list(STATES)},
            "need_help": {"type": "BOOLEAN"},
            "would_accept": {"type": "BOOLEAN"},
            "confidence": {"type": "STRING", "enum": list(CONFIDENCE)},
            "reason": {"type": "STRING"},
        },
        "required": ["state", "need_help", "would_accept", "confidence", "reason"],
    }
    thinking = types.ThinkingConfig(thinking_level=thinking_level) if thinking_level else None
    config = types.GenerateContentConfig(system_instruction=SYSTEM, response_mime_type="application/json",
                                         response_schema=schema, thinking_config=thinking)

    def ask(text: str) -> tuple[str, dict]:
        r = client.models.generate_content(model=model, contents=text, config=config)
        u = r.usage_metadata
        usage = {"input": getattr(u, "prompt_token_count", None) or 0,
                 "output": (getattr(u, "candidates_token_count", None) or 0) + (getattr(u, "thoughts_token_count", None) or 0)}
        return r.text or "", usage

    return ask


def claude_judge(model: str, project: str = PROJECT, location: str = LOCATION, max_tokens: int = 8000) -> Ask:
    from anthropic import AnthropicVertex

    client = AnthropicVertex(project_id=project, region=location)

    def ask(text: str) -> tuple[str, dict]:
        r = client.messages.create(model=model, max_tokens=max_tokens, system=SYSTEM,
                                   messages=[{"role": "user", "content": text}])
        reply = "".join(b.text for b in r.content if b.type == "text")
        return reply, {"input": r.usage.input_tokens, "output": r.usage.output_tokens}

    return ask


def open_model_judge(model: str, project: str = PROJECT, location: str = LOCATION, max_tokens: int = 8000) -> Ask:
    """An open model Google hosts on Vertex (Model-as-a-Service, e.g. "deepseek-ai/deepseek-v4.1-flash-maas"),
    called through the OpenAI SDK at Vertex's OpenAI-compatible endpoint. The Google access token lasts an hour,
    so it is refreshed whenever it has expired."""
    import google.auth
    from google.auth.transport.requests import Request
    from openai import OpenAI

    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
    base_url = f"https://{host}/v1/projects/{project}/locations/{location}/endpoints/openapi"
    lock = threading.Lock()

    def ask(text: str) -> tuple[str, dict]:
        with lock:
            if not creds.valid:
                creds.refresh(Request())
            token = creds.token
        client = OpenAI(base_url=base_url, api_key=token, default_headers={"x-goog-user-project": project})
        r = client.chat.completions.create(model=model, max_tokens=max_tokens,
                                           messages=[{"role": "system", "content": SYSTEM},
                                                     {"role": "user", "content": text}])
        reply = re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "", flags=re.S)
        u = r.usage
        return reply, {"input": getattr(u, "prompt_tokens", 0) or 0, "output": getattr(u, "completion_tokens", 0) or 0}

    return ask


def make_judge(name: str, project: str = PROJECT, location: str = LOCATION) -> Ask:
    if name.startswith("gemini-4"):
        # Same thinking level for every Gemini 4 judge. Hydrogen defaults to HIGH, which used ~10x the output
        # tokens of the others on the test moments for the same answers.
        return gemini_judge(name, project, location, thinking_level="MEDIUM")
    if name.startswith("gemini"):
        return gemini_judge(name, project, location)
    if name.startswith("claude"):
        return claude_judge(name, project, location)
    if name.endswith("-maas"):
        return open_model_judge(name, project, location)
    raise ValueError(f"unknown judge {name!r}")


# ---- running over the moments ----------------------------------------------------------------------------------

def read_judgments(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def current(row: dict) -> bool:
    """A valid answer given the current judge instructions."""
    return bool(row.get("ok")) and row.get("prompt") == PROMPT_VERSION


def done_pairs(rows: list[dict]) -> set[tuple[str, str]]:
    return {(r["id"], r["judge"]) for r in rows if current(r)}


def judge_one(ask: Ask, m: Moment, judge: str, tries: int = 4, wait_s: float = 4.0) -> dict:
    """One judge on one moment, retried on errors and on replies that do not fit the format."""
    error = ""
    for k in range(tries):
        try:
            text, usage = ask(prompt(m))
        except Exception as e:                      # network, quota, server: wait and retry
            error = f"{type(e).__name__}: {e}"
        else:
            try:
                v = parse(text)
                return {"id": m.id, "judge": judge, "prompt": PROMPT_VERSION, "ok": True, **asdict(v), "usage": usage,
                        "raw": text}
            except ValueError as e:
                error = f"unparsable reply ({e}): {text[:300]}"
        if k + 1 < tries:
            time.sleep(wait_s * 2 ** k)
    return {"id": m.id, "judge": judge, "prompt": PROMPT_VERSION, "ok": False, "error": error}


def run(moments: list[Moment], judges: dict[str, Ask], out: Path, workers: int = 4,
        log: Callable[[str], None] = print) -> list[dict]:
    """Every judge on every moment that has no valid answer yet; rows appended to `out` as they finish."""
    have = done_pairs(read_judgments(out))
    todo = [(m, j) for m in moments for j in judges if (m.id, j) not in have]
    log(f"{len(todo)} answers to get ({len(have)} already in {out})")
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    new: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool, out.open("a", encoding="utf-8") as f:
        futures = {pool.submit(judge_one, judges[j], m, j): (m.id, j) for m, j in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            with lock:
                f.write(json.dumps(row) + "\n")
                f.flush()
                new.append(row)
            status = f"{row['state']}, need={row['need_help']}, accept={row['would_accept']}" if row["ok"] else row["error"][:120]
            log(f"[{n}/{len(todo)}] {row['id']} {row['judge']}: {status}")
    return new


# ---- combining the votes -------------------------------------------------------------------------------------

def _majority(values: list) -> object:
    """The most common value if it has a strict majority of the votes, else None (a tie)."""
    if not values:
        return None
    value, count = Counter(values).most_common(1)[0]
    return value if count * 2 > len(values) else None


def combine(moments: list[Moment], rows: list[dict], judges=JUDGES) -> list[dict]:
    """One label per moment from the latest valid answer of each judge.

    `positive` (the assistant should speak) is the majority of per-judge (need_help AND would_accept), as in PRISM.
    With an even number of answers a tie counts as False for the yes/no labels and "unclear" for the state.
    """
    latest: dict[tuple[str, str], dict] = {}
    for r in rows:
        if current(r) and r["judge"] in judges:
            latest[(r["id"], r["judge"])] = r
    out = []
    for m in moments:
        votes = {j: latest[(m.id, j)] for j in judges if (m.id, j) in latest}
        if not votes:
            continue
        v = list(votes.values())
        out.append({
            "id": m.id, "time": m.time, "day": m.day, "stratum": m.stratum, "stuck_score": m.stuck_score,
            "trigger": m.trigger, "n_judges": len(v),
            "state": _majority([x["state"] for x in v]) or "unclear",
            "need_help": bool(_majority([x["need_help"] for x in v])),
            "would_accept": bool(_majority([x["would_accept"] for x in v])),
            "positive": bool(_majority([x["need_help"] and x["would_accept"] for x in v])),
            "unanimous": len(v) == len(judges) and len({(x["state"], x["need_help"], x["would_accept"]) for x in v}) == 1,
            "votes": {j: {k: x[k] for k in ("state", "need_help", "would_accept", "confidence", "reason")}
                      for j, x in votes.items()},
        })
    return out


def fleiss_kappa(table: list[list[int]]) -> float:
    """Fleiss' kappa. table[i][c] = how many raters put item i in category c; every row has the same total."""
    if not table:
        return float("nan")
    n = sum(table[0])
    if n < 2 or any(sum(row) != n for row in table):
        raise ValueError("every item needs the same number (2+) of ratings")
    items = len(table)
    p_cat = [sum(row[c] for row in table) / (items * n) for c in range(len(table[0]))]
    p_item = [(sum(x * x for x in row) - n) / (n * (n - 1)) for row in table]
    p_bar, p_exp = sum(p_item) / items, sum(p * p for p in p_cat)
    return float("nan") if p_exp == 1 else (p_bar - p_exp) / (1 - p_exp)


def agreement(labels: list[dict], judges=JUDGES) -> dict[str, float]:
    """Fleiss' kappa between the judges, on moments every judge answered."""
    full = [x for x in labels if x["n_judges"] == len(judges)]
    out = {"moments": float(len(full))}
    if not full:
        return out
    out["state"] = fleiss_kappa([[sum(x["votes"][j]["state"] == s for j in judges) for s in STATES] for x in full])
    for key, fn in (("need_help", lambda v: v["need_help"]), ("would_accept", lambda v: v["would_accept"]),
                    ("positive", lambda v: v["need_help"] and v["would_accept"])):
        yes = [sum(bool(fn(x["votes"][j])) for j in judges) for x in full]
        out[key] = fleiss_kappa([[y, len(judges) - y] for y in yes])
    out["unanimous"] = sum(x["unanimous"] for x in full) / len(full)
    return out


def report(labels: list[dict], judges=JUDGES) -> str:
    lines = [f"{len(labels)} moments labelled"]
    for stratum in ("flagged", "random"):
        part = [x for x in labels if x["stratum"] == stratum]
        if part:
            states = Counter(x["state"] for x in part)
            lines.append(f"  {stratum:8s} n={len(part):3d}  positive {sum(x['positive'] for x in part):3d}  "
                         + "  ".join(f"{s} {states[s]}" for s in (*STATES, "unclear") if states[s]))
    a = agreement(labels, judges)
    if a.get("moments"):
        lines.append(f"agreement on {a['moments']:.0f} moments with all {len(judges)} judges (Fleiss kappa): "
                     f"state {a['state']:.2f}, need_help {a['need_help']:.2f}, would_accept {a['would_accept']:.2f}, "
                     f"positive {a['positive']:.2f}; all judges identical on {a['unanimous']:.0%}")
    return "\n".join(lines)


def usage(rows: list[dict]) -> dict[str, dict[str, int]]:
    """Tokens used per judge, from valid answers to the current instructions."""
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        if current(r) and r.get("usage"):
            u = out.setdefault(r["judge"], {"answers": 0, "input": 0, "output": 0})
            u["answers"] += 1
            u["input"] += r["usage"].get("input", 0)
            u["output"] += r["usage"].get("output", 0)
    return out


def write_labels(labels: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for x in labels:
            f.write(json.dumps(x) + "\n")
