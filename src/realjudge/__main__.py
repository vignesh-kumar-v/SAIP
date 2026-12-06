"""python -m realjudge <command>

  prepare     pick moments from a real ActivityWatch export and write the text each judge reads
  prompt      print exactly what a judge reads for one moment (no model is called)
  judge       ask the LLM judges on Vertex AI to label the moments (costs money; resumes if interrupted)
  votes       combine the judges' answers into one label per moment and report how well they agree
  model       ask SAIP's own model (your endpoint in private.toml) about every moment, as SAIP would
  score       score SAIP's gate and PRISM's gate against the judges' labels (no model needed)
  checksheet  pick ~30 moments for you to label yourself (judges' answers hidden)
  checkscore  how often each judge agrees with your own labels
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import judges as J
from . import selfcheck as S
from .prepare import prepare, read, summary


def cmd_prepare(a) -> int:
    moments = prepare(Path(a.export), Path(a.out), a.n, a.seed)
    print(summary(moments))
    print(f"\nwritten to {a.out} (keep it under data/: git ignores that folder)")
    return 0


def _select(a):
    moments = read(Path(a.moments))
    if a.ids:
        want = set(a.ids.split(","))
        moments = [m for m in moments if m.id in want]
    if a.limit:
        moments = moments[: a.limit]
    return moments


def cmd_prompt(a) -> int:
    m = next((m for m in read(Path(a.moments)) if m.id == a.id), None)
    if m is None:
        print(f"no moment {a.id}", file=sys.stderr)
        return 1
    print("=== system ===\n" + J.SYSTEM + "\n\n=== user ===\n" + J.prompt(m))
    return 0


def cmd_judge(a) -> int:
    moments = _select(a)
    names = a.judges.split(",")
    if not a.project:
        print("error: set GOOGLE_CLOUD_PROJECT or pass --project (the Google Cloud project that runs the judges)",
              file=sys.stderr)
        return 2
    judges = {n: J.make_judge(n, a.project, a.location) for n in names}
    print(f"{len(moments)} moments x {len(names)} judges, project {a.project}, location {a.location}, "
          f"instructions version {J.PROMPT_VERSION}")
    J.run(moments, judges, Path(a.out), a.workers)
    rows = J.read_judgments(Path(a.out))
    for judge, u in J.usage(rows).items():
        print(f"  {judge}: {u['answers']} answers, {u['input']:,} input / {u['output']:,} output tokens")
    failed = {(r["id"], r["judge"]) for r in rows if r.get("prompt") == J.PROMPT_VERSION and not r.get("ok")} - J.done_pairs(rows)
    if failed:
        print(f"{len(failed)} answers still missing; run the same command again to retry them")
    return 0


def cmd_votes(a) -> int:
    names = a.judges.split(",")
    labels = J.combine(read(Path(a.moments)), J.read_judgments(Path(a.judgments)), names)
    J.write_labels(labels, Path(a.out))
    print(J.report(labels, names))
    print(f"\nwritten to {a.out}")
    return 0


def _labels(a):
    names = a.judges.split(",")
    return names, J.combine(read(Path(a.moments)), J.read_judgments(Path(a.judgments)), names)


def cmd_checksheet(a) -> int:
    _, labels = _labels(a)
    if a.rest:
        done = set(S.read_sheets(a.done.split(",")))
        sample = S.rest(read(Path(a.moments)), labels, done, a.seed)
    else:
        sample = S.pick(read(Path(a.moments)), labels, a.n, a.seed)
    S.write_sheet(sample, Path(a.md), Path(a.sheet))
    html = Path(a.md).with_suffix(".html")
    S.write_html(sample, html, Path(a.sheet).name)
    print(f"{len(sample)} moments to label: open {html} in a browser and click your answers")
    print(f"(or read {a.md} and fill in {a.sheet} by hand)")
    return 0


def cmd_checkscore(a) -> int:
    names, labels = _labels(a)
    mine = S.read_sheets(a.sheet.split(","))
    print(f"{len(mine)} moments labelled by you\n")
    print(S.report(S.score(mine, labels, names)))
    return 0


def cmd_model(a) -> int:
    from llm.client import LLMError, OpenAIChatClient
    from llm.config import load_settings

    from . import model as M

    settings = load_settings(a.config)
    cfg = settings.llm
    try:
        client = OpenAIChatClient(cfg)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    moments = _select(a)
    print(f"{len(moments)} moments, endpoint {cfg.base_url}, model {cfg.model}, prompt {a.prompt}")
    try:
        M.run(client, moments, Path(a.out), cfg.model, a.prompt)
    except LLMError as e:
        print(f"error: {e}\nThe answers so far are saved; run the same command again to continue.", file=sys.stderr)
        return 1
    return 0


def cmd_score(a) -> int:
    from llm.config import load_settings

    from . import model as M
    from . import score as SC

    g = load_settings(a.config).gate
    labels = SC.read_labels(Path(a.labels))
    sheets = [x for x in (a.self_check or "").split(",") if x and Path(x).exists()]
    mine = S.read_sheets(sheets) if sheets else None
    text = SC.report(labels, M.read_rows(Path(a.model)), g, a.boot, mine)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
        print(f"\nwritten to {a.out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m realjudge", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="pick moments and write what the judges read")
    p.add_argument("--export", required=True, help="ActivityWatch export (aw-buckets-export.json)")
    p.add_argument("--out", default="data/my-aw/moments.jsonl")
    p.add_argument("--n", type=int, default=300, help="how many moments (default 300)")
    p.add_argument("--seed", type=int, default=7, help="random seed, so the same moments come out every time")
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser("prompt", help="print what a judge reads for one moment")
    p.add_argument("--moments", default="data/my-aw/moments.jsonl")
    p.add_argument("--id", required=True, help="moment id, e.g. m041")
    p.set_defaults(fn=cmd_prompt)

    p = sub.add_parser("judge", help="ask the judges (Vertex AI) to label moments")
    p.add_argument("--moments", default="data/my-aw/moments.jsonl")
    p.add_argument("--out", default="data/my-aw/judgments.jsonl")
    p.add_argument("--judges", default=",".join(J.JUDGES), help="comma-separated model ids")
    p.add_argument("--ids", help="only these moment ids, comma-separated")
    p.add_argument("--limit", type=int, help="only the first N moments")
    p.add_argument("--project", default=J.PROJECT, help="Google Cloud project (default: $GOOGLE_CLOUD_PROJECT)")
    p.add_argument("--location", default=J.LOCATION)
    p.add_argument("--workers", type=int, default=4, help="requests in flight at once")
    p.set_defaults(fn=cmd_judge)

    p = sub.add_parser("votes", help="combine the judges' answers into labels")
    p.add_argument("--moments", default="data/my-aw/moments.jsonl")
    p.add_argument("--judgments", default="data/my-aw/judgments.jsonl")
    p.add_argument("--out", default="data/my-aw/labels.jsonl")
    p.add_argument("--judges", default=",".join(J.JUDGES))
    p.set_defaults(fn=cmd_votes)

    p = sub.add_parser("model", help="ask SAIP's own model about every moment")
    p.add_argument("--moments", default="data/my-aw/moments.jsonl")
    p.add_argument("--out", default="data/my-aw/model.jsonl")
    p.add_argument("--config", help="settings file (default: SAIP's usual lookup, e.g. ./private.toml)")
    p.add_argument("--prompt", default="default", help="SAIP prompt set (default; the chosen setting)")
    p.add_argument("--ids", help="only these moment ids, comma-separated")
    p.add_argument("--limit", type=int, help="only the first N moments")
    p.set_defaults(fn=cmd_model)

    p = sub.add_parser("score", help="score both gates against the judges' labels")
    p.add_argument("--labels", default="data/my-aw/labels.jsonl")
    p.add_argument("--model", default="data/my-aw/model.jsonl")
    p.add_argument("--self-check", default="data/my-aw/self-check-answers.csv", help="your own labels, if any (comma-separated sheets are merged)")
    p.add_argument("--config", help="settings file for the gate parameters (default: SAIP's usual lookup)")
    p.add_argument("--boot", type=int, default=2000, help="bootstrap resamples (0 to skip)")
    p.add_argument("--out", default="data/my-aw/results.txt")
    p.set_defaults(fn=cmd_score)

    for name, fn, help_ in (("checksheet", cmd_checksheet, "pick moments for you to label yourself"),
                            ("checkscore", cmd_checkscore, "compare the judges with your own labels")):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--moments", default="data/my-aw/moments.jsonl")
        p.add_argument("--judgments", default="data/my-aw/judgments.jsonl")
        p.add_argument("--judges", default=",".join(J.JUDGES))
        p.add_argument("--sheet", default="data/my-aw/self-check.csv")
        if name == "checksheet":
            p.add_argument("--md", default="data/my-aw/self-check.md")
            p.add_argument("--n", type=int, default=30)
            p.add_argument("--seed", type=int, default=5)
            p.add_argument("--rest", action="store_true",
                           help="every judged moment you have not labelled yet, instead of a sample of ~30")
            p.add_argument("--done", default="data/my-aw/self-check-answers.csv",
                           help="comma-separated sheets you already filled in (used with --rest)")
        p.set_defaults(fn=fn)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
