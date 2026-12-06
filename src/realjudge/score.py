"""Step 4: score SAIP's gate and PRISM's gate on the real moments against the judges' labels.

Both gates run on the same stored answers of SAIP's model (step 3), so any difference comes from the gate:

* PRISM's gate: tau = C_FA / (C_FA + p_need * C_FN) with fixed costs, asked at every moment (PRISM has no
  classifier in front of the model).
* SAIP: the classifier's trigger first (the model is only asked when the stuck score reaches it), then the same
  formula with costs that move with the stuck score.

The scoring code is `llm.compare`, the same code as the synthetic comparison, so the systems and metrics are
identical. A moment is positive when a majority of judges said need_help AND would_accept (PRISM's label). "Flow"
in the tables is the judges' "focused".

Calibration: SAIP as installed has no calibration file, so the main rows use the model's raw probabilities. Platt
scaling fitted leave-one-day-out on the judges' labels is reported as a check: every day is scored with a
calibration fitted on the other days only.

Caveats printed with the report: half the moments were drawn from ticks the classifier flagged, so counts on the
whole sample over-represent flagged moments (the random half alone is a plain random sample of scored time); the
pilot moments used to pick the judges are left out; positives are few, so intervals are wide.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from llm import compare as C
from llm.calibration import auroc, fit_platt, calibrate
from llm.config import GateParams

from .model import ModelRow
from .selfcheck import PILOT_IDS

IDENTITY = {"need": 1.0, "accept": 1.0}


def rows_for_compare(labels: list[dict], model_rows: list[ModelRow]) -> list[dict]:
    """One row per moment in the shape `llm.compare` reads, pilot moments left out."""
    by_id = {r.id: r for r in model_rows}
    out = []
    for x in labels:
        r = by_id.get(x["id"])
        if r is None or x["id"] in PILOT_IDS:
            continue
        state = "stuck" if x["positive"] else ("flow" if x["state"] == "focused" else x["state"])
        out.append({"id": x["id"], "user": 0, "t": x["time"], "day_str": x["day"], "stratum": x["stratum"],
                    "state": state, "judge_state": x["state"], "need_help": x["need_help"],
                    "would_accept": x["would_accept"], "stuck_score": r.stuck_score, "theta": r.trigger,
                    "p_need_raw": r.p_need_raw, "p_accept_raw": r.p_accept_raw,
                    "stuck_votes": sum(v["state"] == "stuck" for v in x["votes"].values())})
    return out


def platt_leave_one_day_out(rows: list[dict]) -> list[dict]:
    """Rows whose probabilities are replaced by Platt-calibrated ones, each day fitted on the other days.

    p_need is fitted on the judges' need_help label and p_accept on would_accept. A day whose training days hold
    no positive for a probe keeps that probe raw (nothing to fit).
    """
    days = sorted({r["day_str"] for r in rows})
    out = []
    for d in days:
        train = [r for r in rows if r["day_str"] != d]
        fits = {}
        for probe, key in (("need", "need_help"), ("accept", "would_accept")):
            y = np.array([r[key] for r in train], dtype=float)
            p = np.array([r[f"p_{probe}_raw"] for r in train], dtype=float)
            fits[probe] = fit_platt(p, y) if 0 < y.sum() < len(y) else (1.0, 0.0)
        for r in rows:
            if r["day_str"] == d:
                out.append({**r,
                            "p_need_raw": calibrate(r["p_need_raw"], fits["need"][0], bias=fits["need"][1]),
                            "p_accept_raw": calibrate(r["p_accept_raw"], fits["accept"][0], bias=fits["accept"][1])})
    order = {r["id"]: k for k, r in enumerate(rows)}
    return sorted(out, key=lambda r: order[r["id"]])


def _ticks(rows: list[dict]) -> C.Ticks:
    t = C.Ticks(rows, IDENTITY)
    t.day = np.array([r["day_str"] for r in rows])           # resample whole days
    return t


def _block(title: str, rows: list[dict], g: GateParams, n_boot: int) -> list[str]:
    t = _ticks(rows)
    sys_now = C.systems(t, g)
    lines = ["", title, f"   at the configured costs C_FA : C_FN = {g.c0:g} : {g.m0:g} "
                        f"(state-aware alpha {g.alpha:g}, beta {g.beta:g})"]
    lines += C._table([(name, C.metrics(spoke, t)) for name, spoke in sys_now.items()])
    a, b = "PRISM gate, every tick", "SAIP: trigger + state-aware gate"
    if n_boot and t.stuck.any():
        ci = C.bootstrap(sys_now[a], sys_now[b], t, n_boot)
        lines += [f"   SAIP minus PRISM, 95% interval over {len(np.unique(t.day))} resampled days:"]
        lines += [f"     {label:32s}{lo:+.1%} to {hi:+.1%}" for label, (lo, hi) in
                  (("F1", ci["f1"]), ("false-alarm (share of offers)", ci["false_alarm"]),
                   ("focused moments interrupted", ci["flow_interrupted"]))]
    lines.append("   cost-ratio sweep (PRISM's Table 11 ratios)")
    for c0, m0 in C.RATIOS:
        s = C.systems(t, replace(g, c0=c0, m0=m0))
        lines += [f"   C_FA : C_FN = {c0:g} : {m0:g}"] + C._table([(n, C.metrics(s[n], t)) for n in (a, b)])
    return lines


def _speak_rates(rows: list[dict], g: GateParams) -> list[str]:
    """On the random half only (a plain random sample of scored time): how often each system would speak."""
    rand = [r for r in rows if r["stratum"] == "random"]
    if not rand:
        return []
    t = _ticks(rand)
    lines = ["", f"How often each system would speak on ordinary time (random half only, {len(rand)} moments, "
                 f"judge positives {int(t.stuck.sum())}):"]
    for name, spoke in C.systems(t, g).items():
        focused = t.flow.sum()
        lines.append(f"   {name:34s} speaks at {spoke.mean():6.1%} of moments; "
                     f"{(spoke & t.flow).sum()}/{int(focused)} focused moments interrupted")
    return lines


def report(labels: list[dict], model_rows: list[ModelRow], g: GateParams, n_boot: int = 2000,
           mine: dict[str, dict] | None = None) -> str:
    rows = rows_for_compare(labels, model_rows)
    if not rows:
        return "No moments with both judge labels and model answers."
    t = _ticks(rows)
    pos = t.stuck
    votes = np.array([r["stuck_votes"] for r in rows])
    strata = {s: sum(r["stratum"] == s for r in rows) for s in ("flagged", "random")}
    lines = [f"moments scored: {len(rows)} ({strata['flagged']} flagged, {strata['random']} random; "
             f"pilot moments {', '.join(PILOT_IDS)} left out)",
             f"positives (majority of judges: need help AND would accept): {int(pos.sum())}; "
             f"judges' focused: {int(t.flow.sum())}; above the classifier's trigger: {int(t.triggered.sum())}",
             "",
             "Ranking (AUROC; 0.5 = chance). Few positives, so treat these as rough:",
             f"   against the judges' positive label:  classifier stuck score {auroc(t.s, pos):.3f}   "
             f"model p_need {auroc(t.p_need_raw, pos):.3f}   model p_accept {auroc(t.p_accept, pos):.3f}",
             f"   against 'at least one judge said stuck' ({int((votes >= 1).sum())} moments):  classifier "
             f"{auroc(t.s, votes >= 1):.3f}   model p_need {auroc(t.p_need_raw, votes >= 1):.3f}"]
    ceiling = float((t.triggered & pos).sum() / max(1, pos.sum()))
    lines.append(f"   the trigger lets the model see {ceiling:.0%} of positives (the most SAIP's recall can be)")
    lines += _block("1. Raw model probabilities (SAIP as installed: no calibration file)", rows, g, n_boot)
    lines += _block("2. Platt scaling, fitted leave-one-day-out on the judges' labels (a check)",
                    platt_leave_one_day_out(rows), g, n_boot)
    lines += _speak_rates(rows, g)
    if mine:
        own = [r for r in rows if r["id"] in mine]
        for r in own:
            m = mine[r["id"]]
            r["state"] = "stuck" if m["positive"] else ("flow" if m["state"] == "focused" else m["state"])
        if own:
            to = _ticks(own)
            lines += ["", f"3. Against your own labels ({len(own)} moments, your positives {int(to.stuck.sum())}; "
                          "half of them were picked from the judges' stuck calls, so this is a check, not a rate)"]
            lines += C._table([(name, C.metrics(spoke, to)) for name, spoke in C.systems(to, g).items()])
    lines += ["", "false-alarm = FP / (TP + FP) as in ProactiveBench and PRISM (1 - precision); FPR = FP / (FP + TN).",
              "flow hit = share of the judges' focused moments at which the system spoke.",
              "Half the sample was drawn from flagged ticks, so whole-sample rates over-represent them; the",
              "random-half rates above are the ones that describe ordinary time. Labels come from LLM judges checked",
              "against the person on 30 moments (90% agreement on whether to speak). Not comparable row for row",
              "with PRISM's published table."]
    return "\n".join(lines)


def read_labels(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
