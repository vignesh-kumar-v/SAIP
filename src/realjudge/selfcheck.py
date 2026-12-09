"""Check the judges against the person themselves on a sample of moments.

The person labels about 30 moments from the same text the judges read, without seeing the judges' answers or
which moments the classifier flagged. The sample holds every moment the judges called positive by majority, then
moments where only some judges said stuck or speak (together up to half the sample), so we learn which judges are
right when they disagree, and random other moments, so we learn whether they miss real stuck moments. The order is
shuffled. Then `score` reports how often each judge, and the majority, agree with the person.

Moments used to pick the judges and adjust their instructions (PILOT_IDS) are left out, here and when scoring SAIP.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .judges import STATES
from .prepare import Moment

PILOT_IDS = ("m031", "m037", "m198", "m216", "m232")
FIELDS = ("id", "when", "your_state", "need_help", "would_accept", "notes")


def pick(moments: list[Moment], labels: list[dict], n: int = 30, seed: int = 5) -> list[Moment]:
    rng = np.random.default_rng(seed)
    by_id = {m.id: m for m in moments}
    usable = [x for x in labels if x["id"] not in PILOT_IDS]
    majority = [x["id"] for x in usable if x["positive"] or x["state"] == "stuck"]
    disputed = [x["id"] for x in usable if x["id"] not in set(majority)
                and any(v["state"] == "stuck" or (v["need_help"] and v["would_accept"]) for v in x["votes"].values())]
    others = [x["id"] for x in usable if x["id"] not in set(majority) | set(disputed)]
    # every majority positive, then moments where at least one judge said stuck or speak, up to half the sample
    take_pos = list(rng.permutation(majority)[: n // 2]) if majority else []
    take_pos += list(rng.permutation(disputed)[: n // 2 - len(take_pos)]) if disputed else []
    take_rest = list(rng.permutation(others)[: n - len(take_pos)])
    chosen = [by_id[i] for i in take_pos + take_rest]
    return [chosen[i] for i in rng.permutation(len(chosen))]


def rest(moments: list[Moment], labels: list[dict], done: set[str], seed: int = 7) -> list[Moment]:
    """Every judged moment not labelled yet (pilot moments left out), shuffled so the flagged and random halves
    are mixed and stopping part way still leaves a fair sample."""
    judged = {x["id"] for x in labels}
    todo = [m for m in moments if m.id in judged and m.id not in done and m.id not in PILOT_IDS]
    rng = np.random.default_rng(seed)
    return [todo[i] for i in rng.permutation(len(todo))]


def _when(m: Moment) -> str:
    return datetime.strptime(m.local, "%Y-%m-%d %H:%M:%S").strftime("%a %b %d, %I:%M %p")


def write_sheet(sample: list[Moment], md: Path, sheet: Path) -> None:
    """A readable page with each moment's text, and a CSV to fill in (one row per moment)."""
    lines = ["# Your own check: what were you doing?\n",
             "For each moment, read what happened in the 5 minutes before it and the 2 minutes after, then fill in "
             f"its row in `{sheet.name}`:\n",
             f"- **your_state**: one of {', '.join(STATES)}",
             "- **need_help**: y or n. Would a short, well-timed offer of help have been useful right then?",
             "- **would_accept**: y or n. If it had popped up right then, would you have accepted rather than dismissed it?",
             "- **notes**: optional\n",
             "Stuck means trying to make progress for two minutes or more and not managing. Going back and forth "
             "between Claude and your work counts as stuck only if you weren't getting anywhere.\n"]
    for k, m in enumerate(sample, 1):
        lines.append(f"\n## {k}. {m.id}: {_when(m)}\n\n```\n{m.before}\n\n{m.after}\n```")
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with sheet.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for m in sample:
            w.writerow({"id": m.id, "when": _when(m), "your_state": "", "need_help": "", "would_accept": "", "notes": ""})


def write_html(sample: list[Moment], path: Path, sheet_name: str = "self-check.csv") -> None:
    """A page to label the moments by clicking. Answers are kept in the browser as you go (closing the page loses
    nothing) and a button downloads them as the CSV that `checkscore` reads. Nothing leaves the computer."""
    data = [{"id": m.id, "when": _when(m), "before": m.before, "after": m.after} for m in sample]
    payload = json.dumps({"moments": data, "states": list(STATES), "fields": list(FIELDS), "sheet": sheet_name})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_HTML.replace("__DATA__", payload.replace("</", "<\\/")), encoding="utf-8")


_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SAIP self-check</title>
<style>
  :root { --ink:#1d1f23; --muted:#6b7079; --line:#e3e5e8; --bg:#f7f7f5; --card:#fff; --accent:#2f5bd3; --done:#2e7d4f; }
  * { box-sizing:border-box; }
  body { margin:0; font:15px/1.5 -apple-system, system-ui, sans-serif; color:var(--ink); background:var(--bg); }
  header { position:sticky; top:0; z-index:2; background:var(--card); border-bottom:1px solid var(--line);
           padding:12px 24px; display:flex; gap:16px; align-items:center; flex-wrap:wrap; }
  header h1 { font-size:16px; margin:0; }
  .bar { flex:1; min-width:160px; height:8px; background:var(--line); border-radius:4px; overflow:hidden; }
  .bar i { display:block; height:100%; width:0; background:var(--done); transition:width .2s; }
  #count { color:var(--muted); font-variant-numeric:tabular-nums; }
  button.primary { background:var(--accent); color:#fff; border:0; border-radius:6px; padding:8px 14px; font:inherit; cursor:pointer; }
  main { max-width:980px; margin:0 auto; padding:20px 24px 80px; }
  .intro { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:14px 18px; margin-bottom:20px; }
  .intro p { margin:6px 0; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:16px 18px; margin-bottom:18px; }
  .card.complete { border-left:4px solid var(--done); }
  .card h2 { font-size:15px; margin:0 0 10px; display:flex; justify-content:space-between; }
  .card h2 span { color:var(--muted); font-weight:normal; }
  .texts { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
  @media (max-width:800px) { .texts { grid-template-columns:1fr; } }
  pre { margin:0; white-space:pre-wrap; word-break:break-word; font:12.5px/1.45 ui-monospace, Menlo, monospace;
        background:#f3f4f6; border-radius:6px; padding:10px; max-height:340px; overflow:auto; }
  .label { font-size:12px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); margin:2px 0 4px; }
  .q { display:flex; align-items:center; gap:10px; margin-top:12px; flex-wrap:wrap; }
  .q .name { width:240px; font-weight:600; }
  .q .help { color:var(--muted); font-weight:normal; font-size:13px; display:block; }
  .opts { display:flex; gap:6px; flex-wrap:wrap; }
  .opts button { border:1px solid var(--line); background:#fff; border-radius:16px; padding:5px 12px; font:inherit; cursor:pointer; }
  .opts button.on { background:var(--accent); border-color:var(--accent); color:#fff; }
  input.notes { flex:1; min-width:200px; border:1px solid var(--line); border-radius:6px; padding:6px 8px; font:inherit; }
</style></head>
<body>
<header>
  <h1>SAIP self-check</h1><div class="bar"><i id="bar"></i></div><span id="count"></span>
  <button class="primary" id="next">Next unanswered</button>
  <button class="primary" id="download">Download answers (CSV)</button>
</header>
<main>
  <div class="intro">
    <p>For each moment, read what you were doing in the <b>5 minutes before</b> it and the <b>2 minutes after</b>, then answer about <b>that moment</b>.</p>
    <p><b>Stuck</b> means trying to make progress for about two minutes or more and not managing. Going back and forth between Claude and your work counts as stuck only if you weren't getting anywhere.</p>
    <p>Your answers are saved in this browser as you click, so you can close the page and come back. When you finish, press <b>Download answers</b> and tell Claude.</p>
  </div>
  <div id="list"></div>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById("data").textContent);
const KEY = "saip-selfcheck:" + D.moments.map(m => m.id).join(",");
let store = null;
try { localStorage.getItem(KEY); store = localStorage; } catch (e) { store = null; }
const answers = JSON.parse((store && store.getItem(KEY)) || "{}");
if (!store) {
  const w = document.createElement("p");
  w.innerHTML = "<b>Note:</b> this browser won't save answers for this page, so don't close it before you download.";
  document.querySelector(".intro").appendChild(w);
}
const QUESTIONS = [
  ["your_state", "Your state", "", D.states],
  ["need_help", "Would help have been useful?", "a short, well-timed offer, right then", ["y", "n"]],
  ["would_accept", "Would you have accepted it?", "if it popped up right then, rather than dismiss it", ["y", "n"]],
];
const list = document.getElementById("list");

function complete(id) { const a = answers[id] || {}; return QUESTIONS.every(([k]) => a[k]); }
function save() {
  if (store) store.setItem(KEY, JSON.stringify(answers));
  const n = D.moments.filter(m => complete(m.id)).length;
  document.getElementById("count").textContent = n + " / " + D.moments.length + " done";
  document.getElementById("bar").style.width = (100 * n / D.moments.length) + "%";
}
function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }

D.moments.forEach((m, i) => {
  answers[m.id] = answers[m.id] || {};
  const card = el("section", "card"); card.id = m.id;
  const h = el("h2", null, (i + 1) + ". " + m.when); h.appendChild(el("span", null, m.id)); card.appendChild(h);
  const texts = el("div", "texts");
  [["Before the moment", m.before], ["After the moment", m.after]].forEach(([t, body]) => {
    const box = el("div"); box.appendChild(el("div", "label", t)); box.appendChild(el("pre", null, body)); texts.appendChild(box);
  });
  card.appendChild(texts);
  QUESTIONS.forEach(([key, name, help, opts]) => {
    const q = el("div", "q"); const nm = el("div", "name", name);
    if (help) nm.appendChild(el("span", "help", help));
    q.appendChild(nm);
    const o = el("div", "opts");
    opts.forEach(v => {
      const b = el("button", answers[m.id][key] === v ? "on" : "", v === "y" ? "yes" : v === "n" ? "no" : v);
      b.type = "button";
      b.onclick = () => {
        answers[m.id][key] = v;
        o.querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
        card.classList.toggle("complete", complete(m.id)); save();
      };
      o.appendChild(b);
    });
    q.appendChild(o); card.appendChild(q);
  });
  const nq = el("div", "q"); nq.appendChild(el("div", "name", "Notes (optional)"));
  const inp = el("input", "notes"); inp.value = answers[m.id].notes || "";
  inp.oninput = () => { answers[m.id].notes = inp.value; save(); };
  nq.appendChild(inp); card.appendChild(nq);
  card.classList.toggle("complete", complete(m.id));
  list.appendChild(card);
});
save();

document.getElementById("next").onclick = () => {
  const left = D.moments.filter(m => !complete(m.id));
  if (left.length) document.getElementById(left[0].id).scrollIntoView({behavior: "smooth"});
};

document.getElementById("download").onclick = () => {
  const left = D.moments.filter(m => !complete(m.id));
  if (left.length && !confirm(left.length + " moments are not finished. Download anyway? (Unfinished ones are skipped when scoring.)")) {
    document.getElementById(left[0].id).scrollIntoView({behavior: "smooth"}); return;
  }
  const q = s => '"' + String(s == null ? "" : s).replace(/"/g, '""') + '"';
  const rows = [D.fields.join(",")].concat(D.moments.map(m => {
    const a = answers[m.id] || {};
    return [m.id, m.when, a.your_state, a.need_help, a.would_accept, a.notes].map(q).join(",");
  }));
  const blob = new Blob([rows.join("\n") + "\n"], {type: "text/csv"});
  const link = document.createElement("a"); link.href = URL.createObjectURL(blob); link.download = D.sheet; link.click();
};
</script>
</body></html>
"""


def _yes(s: str) -> bool | None:
    s = (s or "").strip().lower()
    return True if s in ("y", "yes", "true", "1") else False if s in ("n", "no", "false", "0") else None


def read_sheet(path: Path) -> dict[str, dict]:
    """Filled rows only: {id: {state, need_help, would_accept, positive}}."""
    out = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            state = (row.get("your_state") or "").strip().lower()
            need, accept = _yes(row.get("need_help")), _yes(row.get("would_accept"))
            if state in STATES and need is not None and accept is not None:
                out[row["id"]] = {"state": state, "need_help": need, "would_accept": accept, "positive": need and accept}
    return out


def read_sheets(paths) -> dict[str, dict]:
    """Several sheets merged; a moment labelled in a later sheet replaces an earlier answer."""
    out = {}
    for path in paths:
        out.update(read_sheet(Path(path)))
    return out


def cohen_kappa(a: list, b: list) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    cats = sorted(set(a) | set(b), key=str)
    p_obs = sum(x == y for x, y in zip(a, b)) / n
    p_exp = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return float("nan") if p_exp == 1 else (p_obs - p_exp) / (1 - p_exp)


def score(mine: dict[str, dict], labels: list[dict], judges) -> list[dict]:
    """Agreement with the person, for each judge and for the majority label."""
    by_id = {x["id"]: x for x in labels}
    ids = [i for i in mine if i in by_id]
    raters = {"majority": {i: by_id[i] for i in ids}}
    for j in judges:
        raters[j] = {i: {**by_id[i]["votes"][j], "positive": by_id[i]["votes"][j]["need_help"]
                         and by_id[i]["votes"][j]["would_accept"]} for i in ids if j in by_id[i]["votes"]}
    rows = []
    for name, got in raters.items():
        common = [i for i in ids if i in got]
        if not common:
            continue
        row = {"rater": name, "moments": len(common)}
        for key in ("state", "positive"):
            you, them = [mine[i][key] for i in common], [got[i][key] for i in common]
            row[f"{key}_agree"] = sum(x == y for x, y in zip(you, them)) / len(common)
            row[f"{key}_kappa"] = cohen_kappa(you, them)
        you_stuck = [i for i in common if mine[i]["state"] == "stuck"]
        they_stuck = [i for i in common if got[i]["state"] == "stuck"]
        row["you_stuck"] = len(you_stuck)
        row["stuck_found"] = sum(got[i]["state"] == "stuck" for i in you_stuck)
        row["stuck_false_alarms"] = sum(mine[i]["state"] != "stuck" for i in they_stuck)
        rows.append(row)
    return rows


def report(rows: list[dict]) -> str:
    out = [f"{'rater':40s}{'n':>4s}{'state agree':>13s}{'kappa':>7s}{'speak agree':>13s}{'kappa':>7s}"
           f"{'your stuck found':>18s}{'false stuck':>13s}"]
    for r in rows:
        found = f"{r['stuck_found']}/{r['you_stuck']}"
        out.append(f"{r['rater']:40s}{r['moments']:4d}{r['state_agree']:13.0%}{r['state_kappa']:7.2f}"
                   f"{r['positive_agree']:13.0%}{r['positive_kappa']:7.2f}{found:>18s}{r['stuck_false_alarms']:13d}")
    return "\n".join(out)
