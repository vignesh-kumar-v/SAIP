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
from llm.calibration import auroc, fit_platt, calibrate, logit
from llm.config import GateParams

from .model import ModelRow
from .selfcheck import PILOT_IDS

IDENTITY = {"need": 1.0, "accept": 1.0}


def rows_for_compare(labels: list[dict], model_rows: list[ModelRow],
                     mine: dict[str, dict] | None = None) -> list[dict]:
    """One row per moment in the shape `llm.compare` reads, pilot moments left out.

    With `mine` (the person's own labels) the truth comes from the person and moments they did not label are left
    out; otherwise it comes from the judges' majority."""
    by_id = {r.id: r for r in model_rows}
    out = []
    for x in labels:
        r = by_id.get(x["id"])
        if r is None or x["id"] in PILOT_IDS or (mine is not None and x["id"] not in mine):
            continue
        t = mine[x["id"]] if mine is not None else x
        # positive = would want help AND accept it; a stuck moment where an offer was not wanted is a negative
        state = ("stuck" if t["positive"] else "flow" if t["state"] == "focused"
                 else "stuck, no offer wanted" if t["state"] == "stuck" else t["state"])
        out.append({"id": x["id"], "user": 0, "t": x["time"], "day_str": x["day"], "stratum": x["stratum"],
                    "state": state, "judge_state": x["state"], "need_help": t["need_help"],
                    "would_accept": t["would_accept"], "stuck_score": r.stuck_score, "theta": r.trigger,
                    "p_need_raw": r.p_need_raw, "p_accept_raw": r.p_accept_raw,
                    "judge_positive": x["positive"],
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


def fit_fused(p, s, y, eps: float = 1e-3, ridge: float = 1e-3) -> list[float]:
    """State fusion (vshini-6, branch state-fusion, commit 0d4e190): a logistic regression of the label on
    [logit(p_model), stuck score], giving p = sigmoid(w * logit(p) + v * s + b). Returns [w, v, b]. The same
    Newton fit and smoothed targets as that commit, copied here because the branch is not merged."""
    p, s, y = np.asarray(p, float), np.asarray(s, float), np.asarray(y, bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    t = np.where(y, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))
    q = np.clip(p, eps, 1 - eps)
    X = np.column_stack([np.log(q / (1 - q)), s, np.ones_like(s)])
    w = np.array([1.0, 0.0, 0.0])
    for _ in range(200):
        m = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -500, 500)))
        grad = X.T @ (m - t) + ridge * w
        H = (X * (m * (1 - m))[:, None]).T @ X + ridge * np.eye(3)
        step = np.clip(np.linalg.solve(H, grad), -5, 5)
        w = w - step
        if np.abs(step).max() < 1e-10:
            break
    return [float(x) for x in w]


def _fused(p: float, s: float, f: list[float], eps: float = 1e-3) -> float:
    z = f[0] * logit(min(max(p, eps), 1 - eps)) + f[1] * s + f[2]
    return float(1.0 / (1.0 + np.exp(-z)))


def fused_leave_one_day_out(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Rows whose probabilities are the fused ones, each day fitted on the other days only; and the fits per day."""
    days = sorted({r["day_str"] for r in rows})
    out, fits_by_day = [], []
    for d in days:
        train = [r for r in rows if r["day_str"] != d]
        fits = {}
        for probe, key in (("need", "need_help"), ("accept", "would_accept")):
            y = np.array([r[key] for r in train], dtype=bool)
            fits[probe] = (fit_fused([r[f"p_{probe}_raw"] for r in train], [r["stuck_score"] for r in train], y)
                           if 0 < y.sum() < len(y) else [1.0, 0.0, 0.0])
        fits_by_day.append({"day": d, **fits})
        out += [{**r, "p_need_raw": _fused(r["p_need_raw"], r["stuck_score"], fits["need"]),
                 "p_accept_raw": _fused(r["p_accept_raw"], r["stuck_score"], fits["accept"])}
                for r in rows if r["day_str"] == d]
    order = {r["id"]: k for k, r in enumerate(rows)}
    return sorted(out, key=lambda r: order[r["id"]]), fits_by_day


def _in_sample_fusion(rows: list[dict]) -> list[str]:
    """An optimistic upper bound: fused weights fitted on every moment and scored on the same moments. How many
    times each score must speak (highest first) to catch half the positives."""
    y = np.array([r["state"] == "stuck" for r in rows])
    p = np.array([r["p_need_raw"] for r in rows])
    s = np.array([r["stuck_score"] for r in rows])
    need = np.array([r["need_help"] for r in rows], dtype=bool)
    if not (0 < need.sum() < len(need)) or not y.any():
        return []
    f = fit_fused(p, s, need)
    fp = np.array([_fused(a, b, f) for a, b in zip(p, s)])
    half = int(np.ceil(y.sum() / 2))

    def speaks(score: np.ndarray) -> int:
        return int(np.argmax(np.cumsum(y[np.argsort(-score)]) >= half)) + 1

    out = [f"   optimistic upper bound (fitted and scored on the same moments): w {f[0]:.2f}, v {f[1]:+.2f}, "
           f"b {f[2]:+.2f}; AUROC fused {auroc(fp, y):.3f}; speaks needed to catch {half} of {int(y.sum())}:"]
    out += [f"     {name:12s}{speaks(sc):4d} (precision {half / speaks(sc):.1%})"
            for name, sc in (("fused", fp), ("model", p), ("classifier", s))]
    return out


FUSED_RECALLS = (0.3, 0.5, 0.8)


def _fusion_section(rows: list[dict], g: GateParams, n_boot: int, who: str) -> list[str]:
    """SAIP with the stuck score fused into its probability (no trigger) against PRISM's gate with its best
    calibration (Platt), both fitted leave-one-day-out, compared at matched recall as in the state-fusion commit."""
    platt = _ticks(platt_leave_one_day_out(rows))
    fused_rows, fits = fused_leave_one_day_out(rows)
    fused = _ticks(fused_rows)
    fixed_g = replace(g, alpha=0.0, beta=0.0)
    names = ("PRISM gate (Platt), every moment", "SAIP fused, state-aware costs", "SAIP fused, fixed costs")

    def spoke(name: str, m0: float) -> np.ndarray:
        gg = replace(g, c0=1.0, m0=m0)
        if name == names[0]:
            return C.gate_speaks(platt, replace(fixed_g, c0=1.0, m0=m0))
        return C.gate_speaks(fused, gg if name == names[1] else replace(fixed_g, c0=1.0, m0=m0))

    def at(name: str, target: float):
        for m0 in np.geomspace(0.05, 2000.0, 121):
            m = C.metrics(spoke(name, float(m0)), fused)
            if m["recall"] >= target:
                return float(m0), m
        return None

    w = np.array([[f["need"][0], f["need"][1]] for f in fits])
    lines = ["", f"3. State fusion: the stuck score inside the probability (no trigger), fitted leave-one-day-out on "
                 f"{who} labels",
             f"   p = sigmoid(w * logit(p_model) + v * stuck_score + b); p_need fits over the {len(fits)} days: "
             f"w {w[:, 0].min():.2f} to {w[:, 0].max():.2f}, v {w[:, 1].min():+.2f} to {w[:, 1].max():+.2f}",
             f"   ranking (AUROC): fused p_need {auroc(fused.p_need_raw, fused.stuck):.3f}   "
             f"Platt p_need {auroc(platt.p_need_raw, platt.stuck):.3f}   classifier alone "
             f"{auroc(fused.s, fused.stuck):.3f}",
             "   at the configured costs:"]
    lines += C._table([(n, C.metrics(spoke(n, g.m0 / g.c0), fused)) for n in names])
    lines += _in_sample_fusion(rows)
    for target in FUSED_RECALLS:
        lines.append(f"   matched recall {target:.0%} (each system's miss cost raised until it gets there)")
        hits = {n: at(n, target) for n in names}
        lines += C._table([(f"{n} (m0={h[0]:.2g})"[:34], h[1]) for n, h in hits.items() if h])
        lines += [f"  {n:34s} never gets there" for n, h in hits.items() if not h]
        if n_boot and hits[names[0]] and hits[names[1]]:
            ci = C.bootstrap(spoke(names[0], hits[names[0]][0]), spoke(names[1], hits[names[1]][0]), fused, n_boot)
            lines += [f"   SAIP fused minus PRISM, 95% interval over {len(np.unique(fused.day))} resampled days:"]
            lines += [f"     {label:32s}{lo:+.1%} to {hi:+.1%}" for label, (lo, hi) in
                      (("F1", ci["f1"]), ("precision", (-ci["false_alarm"][1], -ci["false_alarm"][0])),
                       ("focused moments interrupted", ci["flow_interrupted"]))]
    return lines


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
                 f"positives {int(t.stuck.sum())}):"]
    for name, spoke in C.systems(t, g).items():
        focused = t.flow.sum()
        lines.append(f"   {name:34s} speaks at {spoke.mean():6.1%} of moments; "
                     f"{(spoke & t.flow).sum()}/{int(focused)} focused moments interrupted")
    return lines


def _ranking(rows: list[dict], who: str) -> list[str]:
    t = _ticks(rows)
    pos = t.stuck
    ceiling = float((t.triggered & pos).sum() / max(1, pos.sum()))
    return ["", f"Ranking against {who} positive label (AUROC; 0.5 = chance; few positives, so treat as rough):",
            f"   classifier stuck score {auroc(t.s, pos):.3f}   model p_need {auroc(t.p_need_raw, pos):.3f}   "
            f"model p_accept {auroc(t.p_accept, pos):.3f}",
            f"   the trigger lets the model see {int((t.triggered & pos).sum())}/{int(pos.sum())} = {ceiling:.0%} of "
            "positives (the most SAIP's recall can be)"]


def _scored(rows: list[dict], g: GateParams, n_boot: int, who: str) -> list[str]:
    lines = _ranking(rows, who)
    lines += _block("1. Raw model probabilities (SAIP as installed: no calibration file)", rows, g, n_boot)
    lines += _block(f"2. Platt scaling, fitted leave-one-day-out on {who} labels (a check)",
                    platt_leave_one_day_out(rows), g, n_boot)
    lines += _fusion_section(rows, g, n_boot, who)
    lines += _speak_rates(rows, g)
    return lines


def report(labels: list[dict], model_rows: list[ModelRow], g: GateParams, n_boot: int = 2000,
           mine: dict[str, dict] | None = None) -> str:
    """With the person's labels on every moment they are the truth and the judges' labels are reported second;
    otherwise the judges' labels are the truth and the person's labels (a sample) are a check."""
    judged = rows_for_compare(labels, model_rows)
    if not judged:
        return "No moments with both judge labels and model answers."
    own = rows_for_compare(labels, model_rows, mine) if mine else []
    strata = {s: sum(r["stratum"] == s for r in judged) for s in ("flagged", "random")}
    lines = [f"moments scored: {len(judged)} ({strata['flagged']} flagged, {strata['random']} random; "
             f"pilot moments {', '.join(PILOT_IDS)} left out)"]
    if own and len(own) == len(judged):
        t = _ticks(own)
        lines += [f"TRUTH: the person's own labels on all {len(own)} moments. Positive = they would have wanted help "
                  f"AND accepted it: {int(t.stuck.sum())} ({sum(r['state'] == 'stuck' and r['stratum'] == 'flagged' for r in own)} flagged, "
                  f"{sum(r['state'] == 'stuck' and r['stratum'] == 'random' for r in own)} random); "
                  f"focused {int(t.flow.sum())}; above the classifier's trigger {int(t.triggered.sum())}"]
        lines += _scored(own, g, n_boot, "the person's")
        tj = _ticks(judged)
        lines += ["", "=" * 100, "", f"FOR COMPARISON: the judges' majority as truth (the earlier main result): "
                  f"{int(tj.stuck.sum())} positives"]
        lines += _ranking(judged, "the judges'")
        lines += _block("Raw model probabilities", judged, g, 0)
    else:
        t = _ticks(judged)
        lines += [f"positives (majority of judges: need help AND would accept): {int(t.stuck.sum())}; "
                  f"judges' focused: {int(t.flow.sum())}; above the classifier's trigger: {int(t.triggered.sum())}"]
        lines += _scored(judged, g, n_boot, "the judges'")
        if own:
            to = _ticks(own)
            lines += ["", f"3. Against your own labels ({len(own)} moments, your positives {int(to.stuck.sum())}; "
                          "a sample, so this is a check, not a rate)"]
            lines += C._table([(name, C.metrics(spoke, to)) for name, spoke in C.systems(to, g).items()])
    lines += ["", "false-alarm = FP / (TP + FP) as in ProactiveBench and PRISM (1 - precision); FPR = FP / (FP + TN).",
              "flow hit = share of focused moments at which the system spoke.",
              "Half the sample was drawn from flagged ticks, so whole-sample rates over-represent them; the",
              "random-half rates are the ones that describe ordinary time. Not comparable row for row with PRISM's",
              "published table."]
    return "\n".join(lines)


def read_labels(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
