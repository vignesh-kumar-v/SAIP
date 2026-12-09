"""python -m llm replay | fit | gate | bench

  replay   run synthetic days through the probes and the gate and report (needs an endpoint, or --mock)
  fit      fit a calibration from rows saved by `replay --out` (no model needed)
  gate     print the bar tau for a grid of stuck scores, to see what the costs do
  bench    run the policies, SAIP's gate included, on ProactiveBench sessions and report (endpoint, or --mock)
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

from . import bench
from .calibration import describe, load_temperatures, save_temperatures
from .client import LLMError, OpenAIChatClient
from .config import load_settings, user_config_dir
from .gate import decide, threshold
from .prompts import VARIANTS
from .replay import DEV_USERS, FRESH_USERS, REAL_USERS, TEST_USERS, MockClient, RowWriter, fit_temps, read_rows, report, run_replay


def cmd_replay(a) -> int:
    settings = load_settings(a.config)
    if a.prompt:
        settings = replace(settings, llm=replace(settings.llm, prompt=a.prompt))
    if a.titles:
        settings = replace(settings, llm=replace(settings.llm, include_titles=True))
    users = {"dev": DEV_USERS, "test": TEST_USERS, "fresh": FRESH_USERS, "real": REAL_USERS,
             "all": range(1, 21)}[a.split]
    cal_path = Path(a.calibration) if a.calibration else user_config_dir() / "calibration.json"
    if a.fit and a.split in ("test", "fresh", "real"):
        print(f"refusing to fit a calibration on the {a.split} people; use --split dev", file=sys.stderr)
        return 2
    temps = load_temperatures(cal_path)
    out = Path(a.out) if a.out else None
    done = []
    if a.resume:
        if not out:
            print("--resume needs --out (the file to continue)", file=sys.stderr)
            return 2
        done = read_rows(out) if out.is_file() else []
        want = (settings.llm.prompt, settings.llm.include_titles)
        other = {(r.prompt, r.titles) for r in done} - {want}
        if other:
            name = lambda k: k[0] + (" + titles" if k[1] else "")
            print(f"{out} holds answers made with '{', '.join(sorted(map(name, other)))}', not '{name(want)}': "
                  "use another --out", file=sys.stderr)
            return 2
    elif out and out.is_file() and out.stat().st_size and not a.overwrite:
        print(f"{out} already exists: add --resume to continue it, --overwrite to start again, or use another --out",
              file=sys.stderr)
        return 2
    if a.mock:
        client, note = MockClient(), "MOCK backend: pipeline check only, says nothing about a real model"
    else:
        try:
            client, note = OpenAIChatClient(settings.llm), f"endpoint {settings.llm.base_url} model {settings.llm.model}"
        except ValueError as e:
            print(f"error: {e}\n(use --mock to run the pipeline without a model)", file=sys.stderr)
            return 2
    print(f"{note}   prompt: {settings.llm.prompt}   titles: {'on' if settings.llm.include_titles else 'off'}")
    if done:
        print(f"{len(done)} ticks already saved in {out}; continuing from there")
    sink = RowWriter(out, append=bool(done)) if out else None
    try:
        rows = run_replay(client, settings, temps, Path(a.data), users, not a.no_hooks, a.stride, a.max_assess,
                          all_ticks=a.all_ticks, skip=len(done), sink=sink, progress=print)
    except LLMError as e:
        print(f"error: {e}", file=sys.stderr)
        if out:
            print(f"The answers so far are saved in {out}; run the same command with --resume to continue.",
                  file=sys.stderr)
        return 1
    finally:
        if sink:
            sink.close()
    rows = done + rows
    if a.fit:
        temps = fit_temps(rows, a.method)
        save_temperatures(cal_path, temps)
        print(f"fitted {describe(temps)}; saved to {cal_path}\n"
              "note: the generator has no acceptance label, so p_accept was fitted on the stuck label as a stand-in")
    print(report(rows, settings, temps))
    if out:
        print(f"\nper-tick rows written to {out}")
    return 0


def cmd_fit(a) -> int:
    """Fit a calibration from saved rows. --triggered-only keeps the ticks past the classifier's trigger: that is what
    SAIP's model is asked about in use, so it is SAIP's calibration. Without it, every tick: PRISM's calibration."""
    try:
        rows = read_rows(Path(a.rows))
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    test = sorted({r.user for r in rows} & (set(TEST_USERS) | set(FRESH_USERS) | set(REAL_USERS)))
    if test:
        print(f"refusing to fit on rows from the test, fresh or real people (users {test}); fit on a --split dev run",
              file=sys.stderr)
        return 2
    if a.triggered_only:
        rows = [r for r in rows if r.stuck_score >= r.theta]
    try:
        temps = fit_temps(rows, a.method)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    save_temperatures(Path(a.out), temps)
    stuck = sum(r.state == "stuck" for r in rows)
    print(f"{len(rows)} ticks ({stuck} stuck){' past the trigger' if a.triggered_only else ''}: "
          f"fitted {describe(temps)}; saved to {a.out}")
    return 0


def cmd_gate(a) -> int:
    g = load_settings(a.config).gate
    print(f"p_need = {a.p_need}   c0:m0 = {g.c0}:{g.m0}   alpha = {g.alpha:.2f}   beta = {g.beta:.2f}")
    print(f"{'stuck s':>8s}{'tau':>8s}   action at p_accept = {a.p_accept}")
    for s in (0.0, 0.04, 0.1, 0.25, 0.45, 0.7, 1.0):
        d = decide(s, a.p_need, a.p_accept, g)
        print(f"{s:8.2f}{threshold(s, a.p_need, g):8.2f}   {d.action}")
    return 0


def cmd_bench(a) -> int:
    settings = load_settings(a.config)
    if a.mock:
        client, model = MockClient(), "mock"
    else:
        try:
            client, model = OpenAIChatClient(settings.llm), settings.llm.model
        except ValueError as e:
            print(f"error: {e}\n(use --mock to run the pipeline without a model)", file=sys.stderr)
            return 2
    sessions = bench.load_sessions(Path(a.data))
    if not sessions:
        print(f"error: no sessions found in {a.data}", file=sys.stderr)
        return 2
    if a.limit:
        sessions = bench.take(sessions, a.limit)
    t0 = time.time()

    def progress(done, total):
        if done % 10 == 0 or done == total:
            print(f"steps {done}/{total}  {time.time() - t0:.0f}s", file=sys.stderr)

    skipped: list = []
    rows = bench.run_probes(client, sessions, Path(a.cache), a.history, progress, model, skipped,
                            prompt_mode=a.prompt_mode, slow_margin=a.slow_margin, gate=settings.gate)
    for name, i, err in skipped:
        print(f"skipped {name} step {i}: {err}", file=sys.stderr)
    print(bench.report(rows, settings, len(skipped), model, a.mock))
    if a.out:
        bench.write_rows(Path(a.out), rows)
        print(f"\nper-step rows written to {a.out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m llm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay", help="replay synthetic days through the probes and the gate")
    r.add_argument("--data", default="data/synthetic")
    r.add_argument("--split", choices=["dev", "test", "fresh", "real", "all"], default="dev",
                   help="fresh = people 21 to 30 (generate with --users 30); real = imported real days (use with "
                        "--data data/real); neither is ever used for fitting")
    r.add_argument("--stride", type=float, default=120.0, help="seconds between sampled ticks")
    r.add_argument("--max-assess", type=int, default=200, help="cap on assessments (each is 2-3 LLM calls)")
    r.add_argument("--no-hooks", action="store_true", help="window, input and AFK only")
    r.add_argument("--fit", action="store_true", help="fit and save a calibration (dev people only)")
    r.add_argument("--method", choices=["temperature", "platt", "fused"], default="temperature",
                   help="with --fit: temperature (scale only), platt (scale and shift), fused (platt + stuck score)")
    r.add_argument("--prompt", choices=VARIANTS, help="prompt set to use instead of [llm] prompt in private.toml")
    r.add_argument("--titles", action="store_true",
                   help="show the model window titles (synthetic data only; the live app follows include_titles)")
    r.add_argument("--resume", action="store_true", help="continue the run saved in --out")
    r.add_argument("--overwrite", action="store_true", help="replace --out if it exists")
    r.add_argument("--mock", action="store_true", help="deterministic stand-in for the model")
    r.add_argument("--calibration", help="where temperatures are read and saved")
    r.add_argument("--config", help="path to private.toml")
    r.add_argument("--out", help="write per-tick rows as jsonl, one line as each tick is assessed")
    r.add_argument("--all-ticks", action="store_true",
                   help="assess every sampled tick, not only those above the classifier's trigger (for `python -m llm.compare`)")
    r.set_defaults(fn=cmd_replay)
    f = sub.add_parser("fit", help="fit a calibration from saved rows (no model needed)")
    f.add_argument("rows", help="rows saved by `replay --split dev --out`")
    f.add_argument("--out", required=True, help="where to save the calibration")
    f.add_argument("--method", choices=["temperature", "platt", "fused"], default="platt",
                   help="fused: the model's answer and the classifier's stuck score in one calibration")
    f.add_argument("--triggered-only", action="store_true",
                   help="only ticks past the classifier's trigger (SAIP's calibration)")
    f.set_defaults(fn=cmd_fit)
    g = sub.add_parser("gate", help="show the bar for a grid of stuck scores")
    g.add_argument("--p-need", type=float, default=0.6)
    g.add_argument("--p-accept", type=float, default=0.5)
    g.add_argument("--config")
    g.set_defaults(fn=cmd_gate)
    b = sub.add_parser("bench", help="score the gate and other policies on ProactiveBench sessions")
    b.add_argument("--data", default="ProactiveAgent/dataset/test_data")
    b.add_argument("--mock", action="store_true", help="deterministic stand-in for the model")
    b.add_argument("--cache", default="data/bench/probes.jsonl", help="probe results, so a run can resume")
    b.add_argument("--history", type=int, default=15, help="how many recent events the model sees")
    b.add_argument("--out", default="data/bench/rows.jsonl", help="write per-step rows as jsonl")
    b.add_argument("--config", help="path to private.toml")
    b.add_argument("--limit", type=int, default=0, help="probe only the first N steps")
    b.add_argument("--prompt-mode", choices=["saip", "proactive", "prism-schema"], default="saip",
                   help="saip (default), proactive, or prism-schema (ProactiveBench-native schema)")
    b.add_argument("--slow-margin", type=float, default=0.0,
                   help="if > 0, run a counterfactual reasoning pass when |p_accept - tau| <= margin")
    b.set_defaults(fn=cmd_bench)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
