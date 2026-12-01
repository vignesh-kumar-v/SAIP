"""Calibration (temperature or Platt scaling) and the metrics that say whether the probabilities are honest.

    temperature:  p_cal = sigmoid(logit(p) / T)          T < 1 sharpens, T > 1 pulls toward 0.5, T = 1 changes nothing
    Platt:        p_cal = sigmoid(logit(p) / T + b)      the same, plus a shift b

Temperature scaling can only stretch or squash the answers around 0.5. A model that says "yes" at about 10% almost
everywhere, while a third of the moments it is asked about are stuck, needs a shift as well: b moves every answer
up (b > 0) or down without changing their order, so the ranking (AUROC) is untouched and only the decisions move.

    fused:        p_cal = sigmoid(w * logit(p) + v * s + b)   s = the classifier's stuck score

The fused form puts the user's state into the probability itself: the model's answer and the classifier's score
are two kinds of evidence (what is on screen; how the person is behaving), and one small logistic regression weighs
them. With w = 1 / T and v = 0 it is Platt scaling.

All are chosen by minimising the negative log-likelihood on held-out labels, one fit per probe. A calibration file
holds T as "need" / "accept" and, for Platt, b as "need_bias" / "accept_bias"; a file without the biases is plain
temperature scaling, so older files load unchanged.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .confidence import clip

T_MIN, T_MAX = 0.05, 20.0


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def calibrate(p: float, T: float = 1.0, eps: float = 1e-3, bias: float = 0.0) -> float:
    z = logit(clip(p, eps)) / T + bias
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def apply(p: float, temps: dict, probe: str, eps: float = 1e-3, s: float | None = None) -> float:
    """Calibrate one raw answer of `probe` ("need" or "accept") with a loaded calibration file.
    A fused calibration also needs the classifier's stuck score s for the same moment."""
    fused = temps.get(f"{probe}_fused")
    if fused is not None:
        if s is None:
            raise ValueError("this calibration is fused with the stuck score: pass s")
        w, v, b = fused
        z = w * logit(clip(p, eps)) + v * float(s) + b
        return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
    return calibrate(p, temps.get(probe, 1.0), eps, temps.get(f"{probe}_bias", 0.0))


def _nll(z: np.ndarray, y: np.ndarray, T: float) -> float:
    q = np.clip(1.0 / (1.0 + np.exp(-z / T)), 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def fit_temperature(p, y, eps: float = 1e-3) -> float:
    """Golden-section search over log T. Needs both classes present, or there is nothing to fit."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    if len(p) == 0 or y.min() == y.max():
        raise ValueError("need labelled examples of both classes to fit a temperature")
    z = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    lo, hi = math.log(T_MIN), math.log(T_MAX)
    g = (math.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = _nll(z, y, math.exp(a)), _nll(z, y, math.exp(b))
    for _ in range(60):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - g * (hi - lo)
            fa = _nll(z, y, math.exp(a))
        else:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo)
            fb = _nll(z, y, math.exp(b))
    return math.exp((lo + hi) / 2)


def _shift_for(z: np.ndarray, t: np.ndarray, a: float) -> float:
    """The best shift b for a fixed slope a (one-dimensional Newton on the log-likelihood)."""
    b = 0.0
    for _ in range(100):
        m = 1.0 / (1.0 + np.exp(-np.clip(a * z + b, -500, 500)))
        step = float(np.sum(m - t)) / max(float(np.sum(m * (1 - m))), 1e-12)
        b -= float(np.clip(step, -5, 5))
        if abs(step) < 1e-10:
            break
    return b


def fit_platt(p, y, eps: float = 1e-3) -> tuple[float, float]:
    """Logistic regression of the label on logit(p): returns (T, b) with p_cal = sigmoid(logit(p) / T + b).

    Newton's method on two parameters (slope a = 1 / T and shift b). As in Platt (1999), the targets are smoothed
    to (n_pos + 1) / (n_pos + 2) and 1 / (n_neg + 2) instead of 1 and 0, so the fit stays finite even when the
    answers separate the classes perfectly. If the slope leaves the allowed range of T, T is clamped and the shift
    refitted for the clamped slope. If the answers rank the wrong way round (a <= 0), T goes to its maximum, which
    makes the answers almost flat, and the shift alone matches the base rate.
    """
    p, y = np.asarray(p, float), np.asarray(y, bool)
    if len(p) == 0 or y.min() == y.max():
        raise ValueError("need labelled examples of both classes to fit a calibration")
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    t = np.where(y, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))
    q = np.clip(p, eps, 1 - eps)
    z = np.log(q / (1 - q))
    X = np.column_stack([z, np.ones_like(z)])
    w = np.array([1.0, 0.0])                            # start at "no change": a = 1, b = 0
    for _ in range(200):
        m = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -500, 500)))
        grad = X.T @ (m - t)
        H = (X * (m * (1 - m))[:, None]).T @ X + 1e-9 * np.eye(2)
        step = np.clip(np.linalg.solve(H, grad), -5, 5)
        w = w - step
        if np.abs(step).max() < 1e-10:
            break
    a = float(w[0])
    if not np.isfinite(a) or a < 1.0 / T_MAX:
        a = 1.0 / T_MAX                                 # no usable ranking: flat answers at the base rate
    elif a > 1.0 / T_MIN:
        a = 1.0 / T_MIN
    else:
        return 1.0 / a, float(w[1])
    return 1.0 / a, _shift_for(z, t, a)


def fit_fused(p, s, y, eps: float = 1e-3, ridge: float = 1e-3) -> list[float]:
    """Logistic regression of the label on [logit(p), s]: returns [w, v, b]. Targets smoothed as in fit_platt."""
    p, s, y = np.asarray(p, float), np.asarray(s, float), np.asarray(y, bool)
    if len(p) == 0 or y.min() == y.max():
        raise ValueError("need labelled examples of both classes to fit a calibration")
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


def fit_calibration(p_need, p_accept, y, method: str = "temperature", s=None) -> dict:
    """Fit both probes against label y. method is "temperature" (scale only), "platt" (scale and shift) or
    "fused" (Platt plus the classifier's stuck score s as a second input)."""
    if method == "fused":
        if s is None:
            raise ValueError("a fused calibration needs the stuck scores")
        return {"method": "fused", "need": 1.0, "accept": 1.0,
                "need_fused": fit_fused(p_need, s, y), "accept_fused": fit_fused(p_accept, s, y)}
    if method == "temperature":
        return {"need": fit_temperature(p_need, y), "accept": fit_temperature(p_accept, y)}
    if method == "platt":
        (tn, bn), (ta, ba) = fit_platt(p_need, y), fit_platt(p_accept, y)
        return {"method": "platt", "need": tn, "need_bias": bn, "accept": ta, "accept_bias": ba}
    raise ValueError(f"unknown calibration method '{method}' (use temperature or platt)")


def describe(temps: dict) -> str:
    """One line for reports, e.g. 'Platt: need T 1.82 b +1.10, accept T 4.09 b +0.60'."""
    if "need_fused" in temps:
        f = lambda k: "w {:.2f} v {:+.2f} b {:+.2f}".format(*temps[k])
        return f"fused with the stuck score: need {f('need_fused')}, accept {f('accept_fused')}"
    if "need_bias" in temps or "accept_bias" in temps:
        return (f"Platt: need T {temps.get('need', 1.0):.2f} b {temps.get('need_bias', 0.0):+.2f}, "
                f"accept T {temps.get('accept', 1.0):.2f} b {temps.get('accept_bias', 0.0):+.2f}")
    return f"temperature: T_need {temps.get('need', 1.0):.2f}, T_accept {temps.get('accept', 1.0):.2f}"


def ece(p, y, bins: int = 10) -> float:
    """Expected calibration error: gap between mean confidence and hit rate, weighted by bin size."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def brier(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def auroc(p, y) -> float:
    """Probability a random positive scores above a random negative (ties count half)."""
    p, y = np.asarray(p, float), np.asarray(y, bool)
    pos, neg = p[y], p[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="stable")
    ranks = np.empty(len(order))
    vals = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(vals):                       # average ranks over ties
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def load_temperatures(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_file():
        return {"need": 1.0, "accept": 1.0}
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {"need": float(data.get("need", 1.0)), "accept": float(data.get("accept", 1.0))}
    for k in ("need_bias", "accept_bias"):
        if k in data:
            out[k] = float(data[k])
    for k in ("need_fused", "accept_fused"):
        if k in data:
            out[k] = [float(x) for x in data[k]]
    if "method" in data:
        out["method"] = str(data["method"])
    return out


def save_temperatures(path: str | Path, temps: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(temps, indent=2), encoding="utf-8")
