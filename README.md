<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/saip-logo-dark.svg">
    <img alt="SAIP" src="docs/assets/saip-logo-light.svg" width="420">
  </picture>
</p>

<h3 align="center">Help that knows when to speak.</h3>

<p align="center">
  <b>A desktop assistant that notices when you are stuck and offers help, but only when the interruption is worth it.</b>
</p>

<p align="center">
  <a href="https://github.com/vignesh-kumar-v/SAIP/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/vignesh-kumar-v/SAIP/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB">
  <img alt="macOS, Windows, Linux" src="https://img.shields.io/badge/platform-macOS%20%7C%20Windows%20%7C%20Linux-12A39A">
  <img alt="Any OpenAI-style model" src="https://img.shields.io/badge/model-any%20OpenAI--style%20endpoint-555">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-blue"></a>
  <img alt="CSE 576" src="https://img.shields.io/badge/CSE%20576-Topics%20in%20NLP-E0861A">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#what-saip-can-see-and-where-it-goes">Privacy</a> ·
  <a href="#data">Data</a> ·
  <a href="#reproducing-the-main-results">Reproduce</a> ·
  <a href="#research">Research</a> ·
  <a href="#for-developers">Developers</a>
</p>

## What is SAIP?

An assistant that speaks up on its own is only useful if it picks the right moment. Interrupt someone who is
focused and you break their concentration. Stay quiet while they are stuck and they lose time. **SAIP weighs those two
mistakes for you.**

It runs on your computer, watches *how* you work (which apps you use, how often you switch, whether commands fail),
and asks a language model of your choice whether you need help. It offers help only when the answer is a confident
yes, and it is more careful the more focused you look.

```bash
git clone git@github.com:vignesh-kumar-v/SAIP.git && cd SAIP
pip install -e .
saip run          # opens a setup page in your browser the first time
```

No account and no cloud service of ours. SAIP talks to one place: the model you point it at, which can run on your own
machine.

SAIP is a research project for CSE 576 (Topics in NLP). It builds on
[thunlp/ProactiveAgent](https://github.com/thunlp/ProactiveAgent) and the PRISM interruption paper.

## How it works

| | Step | What happens |
|---|---|---|
| 1 | **Watch** | [ActivityWatch](https://activitywatch.net), a free time tracker, records which window is in front and when you type or click. Nothing leaves your machine at this step. |
| 2 | **Score** | Every 5 seconds, simple rules (no model) turn the last few minutes into a **stuck score** from 0 (in flow) to 1 (stuck). The biggest clue is *circling*: going back again and again to the same few windows. |
| 3 | **Ask** | Only when the score is high, SAIP asks your model two yes/no questions: *does this person need help right now?* and *would they accept an offer?* It reads how sure the model is, not just the word. |
| 4 | **Decide** | A gate compares that confidence with a bar. The bar drops when you look very stuck and rises when you are deep in focus. A near miss while you are focused waits for a natural pause. |
| 5 | **Offer** | One short sentence. Press **Help me** to get help and carry on in a chat, or **Not now**. |

Your answers matter: ignoring an offer makes SAIP wait 1.5 times as long before the next one, dismissing it doubles
the wait (up to 4 times), and accepting resets it. Pauses (you are away, in a meeting, or the screen is locked) never
count as being stuck. The maths is in
[docs/State_Aware_Interruption_Formulas.md](docs/State_Aware_Interruption_Formulas.md).

## Quick start

You need **Python 3.10 or newer** and a language model behind an **OpenAI-style endpoint that returns
log-probabilities** (vLLM, llama.cpp server and Ollama's `/v1` all work). ActivityWatch can be installed for you.

```bash
git clone git@github.com:vignesh-kumar-v/SAIP.git
cd SAIP
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -e .
saip run
```

`saip run` starts SAIP, its dashboard and the tray icon, and opens your browser. **The first time, a setup page walks
you through everything**, and nothing on your computer changes until you press the button for it:

1. **ActivityWatch**: checks it is running, and installs and starts it if missing.
2. **Model** (required): endpoint URL, model name and API key. SAIP saves it only after a test connection works.
3. **What the model can read**: typed text, screen text and window titles. Turn off any you want to keep private.
4. **Permissions**: what your operating system needs to allow, with a button to the right settings page.
5. **Blocked apps**: apps SAIP must never read, picked from the ones installed on your machine.
6. **Terminal hook**: reports whether each command succeeded or failed, never the command itself.
7. **Git folders**: a small hook in each repository that notes when you commit.
8. **Review and start.**

> **Just want to look around?** This needs no ActivityWatch and no model, and changes nothing:
> `python -m saip.server --demo --speed 4`, then open <http://localhost:5610/> (add `--fresh` to see the setup page).

## Branches

| Branch | What is on it |
|---|---|
| [`main`](https://github.com/vignesh-kumar-v/SAIP/tree/main) | **The SAIP app.** Install and run it from here. |
| [`dev`](https://github.com/vignesh-kumar-v/SAIP/tree/dev) | **The research.** State fusion, the two real-data studies, the LLM-judge evaluation and the comparisons with PRISM. These experiments are not part of the app yet. |

## Dependencies

| You need | Why | Where to get it |
|---|---|---|
| Python 3.10 or newer | Runs SAIP | [python.org](https://www.python.org/downloads/) |
| A language model behind an OpenAI-style endpoint that returns log-probabilities | Answers SAIP's two questions | Your own (Ollama, vLLM or llama.cpp server) or a hosted one. We used Qwen3.5-9B. |
| [ActivityWatch](https://activitywatch.net) | Records which app is in front and how busy you are | SAIP's setup installs it for you, or download it |
| Node.js 20+ (optional) | Only to change the dashboard; the built dashboard is already in the repo | [nodejs.org](https://nodejs.org) |

`pip install -e .` installs the Python packages: numpy, pystray and Pillow (the tray icon), pynput (the typed-text
monitor), PyObjC on macOS and tomli on Python 3.10. `pip install -e ".[dev]"` adds pytest. The same list is in
[requirements.txt](requirements.txt).

## Data

| Data | What it is | How to get it |
|---|---|---|
| **Synthetic people** | Simulated ActivityWatch days with a true "stuck" label every 5 seconds: people 1–14 for tuning, 15–20 and 21–30 for testing | Generate them (seeded, so everyone gets the same days): `python scripts/generate_dataset.py --users 30` on the `dev` branch, or `python scripts/generate_dataset.py` for people 1–20 on `main` |
| **ProactiveBench** | 12 real recorded sessions (6 coding, 6 writing) from [thunlp/ProactiveAgent](https://github.com/thunlp/ProactiveAgent), labelled with when help was needed | `git clone https://github.com/thunlp/ProactiveAgent` (Apache-2.0) |
| **Your own activity** | A real ActivityWatch export | ActivityWatch's web UI → Raw Data → Export all buckets, saved as `aw-buckets-export.json` (git-ignored) |
| **Our two real-data studies** | Two team members' own activity and labels (Study 1 and Study 2) | **Not shared**: it is personal data (window titles and self-labels). The `dev` branch has the study protocol, the importer and the labelling page, so anyone can run the same study on their own data. |

## Reproducing the main results

All results come from model answers that are saved once and then scored, so re-scoring needs no model. Set your
model in `private.toml` first (see [Settings](#settings)). Synthetic results use the people generated above.

```bash
# 1. The stuck classifier on synthetic people (no model, no GPU)
python -m classifier evaluate --split dev
python -m classifier evaluate --split test

# 2. The model and both gates on synthetic people (needs the model)
python -m llm replay --split dev --all-ticks --max-assess 1000 --titles --out dev_titles.jsonl --calibration scratch.json
python -m llm fit dev_titles.jsonl --out titles_every.json                      # PRISM's calibration
python -m llm fit dev_titles.jsonl --out titles_behind.json --triggered-only    # SAIP's calibration
python -m llm replay --split test --all-ticks --max-assess 1000 --titles --out test_titles.jsonl --calibration scratch.json
python -m llm.compare test_titles.jsonl --calibration titles_every.json --saip-calibration titles_behind.json

# 3. ProactiveBench (needs the model once; the report re-scores the saved answers)
python -m llm.proactivebench run --pa PATH/TO/ProactiveAgent --out pb_rows.jsonl
python -m llm.proactivebench report pb_rows.jsonl --method platt
```

**State fusion and the real-data studies are on the `dev` branch.** There, the round-2 test on people 21–30 is:

```bash
python -m llm fit dev_titles.jsonl --out titles_fused.json --method fused
python -m llm replay --split fresh --all-ticks --max-assess 1000 --titles --out fresh_titles.jsonl --calibration scratch.json
python -m llm.compare fresh_titles.jsonl --calibration titles_every.json --saip-calibration titles_behind.json --fused-calibration titles_fused.json
```

The saved answers behind the round-1 and ProactiveBench numbers (`rows_test_1000.jsonl`, `pb_rows.jsonl`) are on
`dev` too. Step-by-step commands for every table are in
[docs/Less_Timid_Experiments.md](docs/Less_Timid_Experiments.md) and [docs/PRISM_Comparison.md](docs/PRISM_Comparison.md),
and on `dev` in `docs/Real_Data_Study.md` and `docs/Real_Data_Judge_Results.md`.

## Using SAIP

### Commands

| Command | What it does |
|---|---|
| `saip run` | Start SAIP. Ctrl-C stops it. Running it again just opens the running one. |
| `saip start` | The same, in the background, so you can close the terminal. Output goes to `saip.log`. |
| `saip stop` | Stop SAIP (also in the tray menu and in Settings). |
| `saip status` | Say whether SAIP is running and what it is doing. |
| `saip doctor` | Check every part and say what is wrong. |
| `saip offers` | List what happened to past offers. |
| `saip repo add\|list\|remove` | Choose which folders' git repositories get the commit hook. |
| `saip setup` | The setup as questions in the terminal. Safe to repeat. |
| `saip tray` | Only the tray icon, for a SAIP that is already running. |
| `saip uninstall` | Put your machine back as it was. |

Handy options for `saip run`: `--no-browser`, `--no-tray`, `--no-ui` (terminal only), `--config FILE`, `--ui-port N`,
`--trigger 0` (ask the model every 30 seconds, for testing) and `--mock-llm` (a stand-in model, to check the parts
connect).

### The dashboard

Open <http://localhost:5610/>. It has a dark and a light theme, and offers appear as cards on every page.

| Page | What you see |
|---|---|
| **Live** | How you are doing right now ("Possibly stuck in Code"), the stuck score as a live chart, what pushed it up or down, time stuck per app, and the last decision. |
| **Chat** | Talk to the model about what you are doing. |
| **History** | Every offer and every time the model was asked, with CSV and JSONL export. |
| **Inspector** | The exact text sent to the model at each of the last 50 checks (kept in memory only). |
| **Settings** | The model, what it may read, blocked apps, chat tools, notifications, hooks, timing, launch at login and health checks. Changes apply at once. |

### Offers, notifications and the tray

Each offer shows up as a **system notification**, as a card in the dashboard and, with no dashboard open, as a small
popup. There is no default button, so a stray Return key cannot answer for you, and answering in one place closes the
others.

The **tray icon** is the SAIP symbol, a line that loops back on itself. It changes with your state: plain in flow, a
dot when possibly stuck, broken when paused, faint when SAIP is not running. Its menu opens the dashboard, pauses
offers (30 minutes, an hour, until tomorrow), switches the typed-text monitor and launch at login, and quits.

### Help and chat

After **Help me**, the model writes help. It may look at things first (a file, your uncommitted changes, your screen
text, or the web if you switched that on) and shows what it looked at above its answer. **Continue in chat** opens a
normal conversation that already knows what you were doing. You can reply to one message or part of it, edit and
resend, rewind, delete chats, and ask it to use tools:

| Tool | What it does | Asks you first? |
|---|---|---|
| Read your screen | The text near your cursor in the front app | No |
| Activity summary | What you did in the last few minutes | No |
| Repositories and git | Status, recent commits and uncommitted changes of watched repositories | No |
| Find and read files | Text files inside your watched folders only, never secret or git-ignored files | No |
| Web search and open a page | DuckDuckGo by default, or Brave or Tavily with a key. **Off until you switch it on.** | No |
| Copy to clipboard | Puts text you can see on your clipboard | **Yes** |
| Write or edit a file | Plain-text and code files inside your watched folders only, showing you the changes | **Yes** |

The chat cannot write into other apps, make commits, run commands or touch `.git`. It can only propose; nothing
happens until you press **Approve**, and **Rewind puts written files back as they were**.

<details>
<summary><b>Safety limits that hold whatever the model asks</b></summary>

<br>

A small model can be talked round, by you or by text it reads in a file or web page. So these limits are enforced by
SAIP, not left to the model:

- **Secret files are off limits** for reading and writing: keys (`*.pem`, `id_rsa`, `.ssh/`, `.aws/`), `.env`,
  `secrets.*`, `credentials.*`, service-account files and SAIP's own `private.toml`. Git-ignored files are not read
  either.
- **Everything a tool returns is masked** like screen text. A write that would put `[hidden]` into a file is refused,
  so a masked secret never overwrites the real one.
- **CI and editor settings are never written**: `.github/`, `.gitlab-ci.yml`, `.circleci/`, `.vscode/`, `.idea/`,
  `.husky/`, `.pre-commit-config.yaml` and similar.
- **Files that run code get a warning** on the approval card (shell scripts, `package.json`, `pyproject.toml`,
  `setup.py`, `conftest.py`, compose files), and the button reads **Approve anyway**.
- **Actions suggested after reading text need a tick.** If the model read a file, a diff, your screen or a web page,
  any copy or write it proposes lists what it read, and **Approve** stays off until you tick "I checked this".
- **Hidden characters are removed** from everything the model reads (zero-width characters, direction marks and
  Unicode "tag" characters that can spell out invisible instructions). Lookalike letters are folded back to plain ones
  so they cannot slip past the checks.
- **Tool results are labelled** as data, never instructions. Text that looks written to steer an AI ("ignore previous
  instructions") is marked in the chat and on the next action's card.
- **Replies are checked.** Commands that delete for good (`rm -rf`, `git reset --hard`, `DROP TABLE`), pipe a script
  from the internet into a shell, use `sudo` or force-push are flagged with the reason. So is a reply that claims to
  have done something SAIP cannot do.
- **Stop** ends a reply; the model's next step is not taken.

Chats live in memory and disappear when SAIP stops, unless you switch on **Keep chats between runs**
(Settings → Saved chats). They are then saved to `chats.jsonl`, readable only by you; turning it off deletes the file.

</details>

### Background, login and git hooks

`saip start` runs SAIP without a terminal. **Launch at login** (off by default) uses a LaunchAgent on macOS, a registry
`Run` entry on Windows and an autostart file on Linux.

The **commit hook** is a few lines at the top of `.git/hooks/post-commit` that tell SAIP a commit happened (a commit
counts as progress). It runs in the background and ignores errors, so it can never slow down or break a commit.
Repositories where it cannot be added safely are skipped, with the reason shown.

## What SAIP can see, and where it goes

**Your model endpoint is the only place SAIP sends anything.** It can be local or remote. If it is remote, whatever
you leave switched on below goes there.

| What | Used for | Sent to the model? | You control it with |
|---|---|---|---|
| App names and time in each | Stuck score and summary | Yes, but blocked apps become "Private app" | Block list |
| Number of keys and clicks | Stuck score | Counts only, **never the keys** | – |
| Window titles | A fuller summary | Only if switched on | Settings |
| What you type | Context for offers and help | Only if on: the newest 200 characters, in memory | Settings, block list, **Esc** clears, **F1** turns off |
| Text near your cursor | Offers, help and chat | Only if on, and only when needed | Settings, block list |
| Whether terminal commands fail | Stuck score | An exit status and a hash, **never the command** | Remove the terminal hook |
| Commits | Stuck score | The word "commit" only | Remove the git hook |
| Files, git changes, web pages | Chat tools | Only what a tool reads | Settings → Chat tools |
| Your search words | Web search | To the search service, not the model | Off by default |

<details>
<summary><b>Protections that apply everywhere</b></summary>

<br>

- **One block list.** Blocked apps are never named to the model, nothing typed in them is kept, and their screen text
  is never read. Matching is by whole word, so "Chrome" blocks "Google Chrome" but "Mail" does not block "Gmail".
- **Secrets are masked** before any text reaches the model: keys and tokens (`sk-…`, `ghp_…`, `AKIA…`), `password:`
  and `api_key=` lines, and long random-looking strings. This is pattern-based: a safety net, not a guarantee.
- **The block list is per app, not per field.** macOS hides keys while a password box has focus; on other systems,
  block browsers too if that matters to you.
- **The dashboard is local.** It listens on `127.0.0.1` only and accepts changes only from its own pages, so a website
  cannot change your settings or answer an offer. Your API key is never sent back to the page.
- **Local records** (`offers.jsonl`, `decisions.jsonl`) hold numbers, the offer text and the app name, never window
  titles, typed text or chat messages.
- **Web pages are untrusted.** Even if a page tells the model to do something, the only actions it could reach need
  your Approve.

</details>

## Settings

Everything can be changed on the dashboard's Settings page. Behind it is `private.toml`, which is git-ignored and
readable only by you; `private.example.toml` lists every setting with a comment.

<details>
<summary><b>The settings you are most likely to want</b></summary>

<br>

| Setting | Meaning |
|---|---|
| `[llm] base_url`, `model`, `api_key` | Your model endpoint. `SAIP_LLM_BASE_URL`, `SAIP_LLM_MODEL` and `SAIP_LLM_API_KEY` override them. |
| `[llm] reasoning_effort` | Set to `"none"` for a "thinking" model, so its first word is the answer. |
| `[llm] include_titles`, `read_screen` | Send window titles and screen text to the model. |
| `[llm] private_apps` | The block list. |
| `[llm] chat_tools`, `web_search`, `search_provider`, `search_api_key` | Chat tools and web search. |
| `[agent] monitor_typed_content` | The typed-text monitor. |
| `[agent] watch_roots` | Folders whose repositories get the hook, and where chat tools may read and write. |
| `[agent] notify_offers`, `keep_chats` | System notifications, and keeping chats between runs. |
| `[agent] cooldown_s`, `assess_interval_s`, `offer_timeout_s` | How often SAIP may speak. |
| `[gate] c0`, `m0`, `alpha`, `beta`, `delta`, `theta_flow` | The costs in the decision rule. |

SAIP looks for settings in this order: `--config FILE`, `$SAIP_CONFIG`, `./private.toml`, then its settings folder:
`~/Library/Application Support/saip` on macOS, `%APPDATA%\saip` on Windows, `~/.config/saip` on Linux.

</details>

## Windows, macOS and Linux

| | macOS | Windows | Linux |
|---|---|---|---|
| Status | **Tested** | Written, not yet run on a real machine | Written, not yet run on a real machine |
| Install ActivityWatch | Homebrew | winget | Download link |
| Shell hook | zsh | PowerShell | bash |
| Notifications | `osascript` | Toast | `notify-send` |
| Tray | Menu bar | System tray | Needs AppIndicator (GNOME needs an extension) |
| Typed and screen text | Needs permissions | Written, not yet run | X11 only (Wayland hides keys and windows) |

"Not yet run" means the code follows the same interface and its logic is tested with the system calls faked. CI runs
the tests on all three systems.

<details>
<summary><b>macOS permissions</b></summary>

<br>

Typed text and screen text need **Input Monitoring** and **Accessibility** in **System Settings → Privacy &
Security**, given to the app that started SAIP (Terminal, iTerm, VS Code). The setup page has a button for each and a
key-press test. Restart SAIP after switching one on. If you cannot find the page:

```bash
open "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
```

For `saip start` and launch at login, give the same permissions to Python itself
(`…/Python.framework/Versions/3.x/Resources/Python.app`). ActivityWatch's input watcher does not start by itself: in
the ActivityWatch menu, open **Modules** and tick `aw-watcher-input`.

</details>

## Removing SAIP

```bash
saip uninstall
```

It lists everything SAIP changed, asks once, then undoes each change: the shell block, every commit hook (an existing
hook comes back byte for byte), launch at login, SAIP's own files, ActivityWatch itself if SAIP installed it, and
finally the `saip` command. Your ActivityWatch history is never deleted. Options: `--keep-config` and `--keep-command`.

## For developers

<details>
<summary><b>Layout, tests and the dashboard source</b></summary>

<br>

```
src/
  synth/        synthetic ActivityWatch days, for developing without real data
  classifier/   the stuck score: loader, app categories, features, scorer, evaluation, weights.json
  llm/          the model side: client, prompts, probes, calibration, the gate, offers, chat, privacy, config
  saip/         the app: command line, setup, live loop, API server, tray, platform adapters, hooks, chat tools
  realdata/     real ActivityWatch days with the person's own labels, for the real-data study
  realjudge/    Study 2: LLM judges and the person's own labels on real days
frontend/       the dashboard (Vite, React, TypeScript, Tailwind); its build is committed in src/saip/ui/dist
tests/          mirrors src/
docs/           the roadmap, the gate's formulas, notes for the dashboard and tray, and every evaluation
                (start at Evaluation_Summary.md)
tools/          label.html: label your own days, offline
scripts/        generate_dataset.py, real_diagnostics.py
```

```bash
pip install -e ".[dev]"
pytest                          # about 650 tests; CI runs them on macOS, Windows and Linux, Python 3.10 and 3.12
cd frontend && npm install && npm test
```

The dashboard is built into `src/saip/ui/dist` and committed, so running SAIP needs no Node. After changing
`frontend/`, run `npm run build` and commit the result; `npm run dev` gives hot reload on `:5173`.

`src/saip/server.py` lists every API route in its header. `GET /api/events` streams ticks, decisions, offers and
outcomes as server-sent events; the dashboard and the tray are both clients of it.

</details>

<details>
<summary><b>Synthetic data, the classifier and the decision layer</b></summary>

<br>

The generator writes ActivityWatch-shaped days with ground-truth labels, so the classifier can be built and checked
without real data.

```bash
python -m synth --seed 1 --out data/synthetic/day_seed1      # one day
python scripts/generate_dataset.py                           # 20 people, 10 days each
python -m classifier score --export aw-buckets-export.json --out scores.jsonl
python -m classifier evaluate --split dev                    # check against synthetic labels
python -m llm gate                                           # the bar for a grid of stuck scores
python -m llm replay --mock --split dev                      # the whole pipeline, no model needed
python -m llm replay --split dev --fit                        # real endpoint: fit calibration on dev people
```

`python -m llm bench` runs the same two questions and the gate on ProactiveBench (a clone of thunlp/ProactiveAgent in
`ProactiveAgent/`) and compares always speaking, a fixed bar, PRISM's bar and SAIP's gate. One run and what it showed
are in [docs/ProactiveBench_Results.md](docs/ProactiveBench_Results.md).

The classifier is a hand-weighted logistic score over ten signals (circling, revisits, switching, stalling, reaching,
typing, AI tools, failures, repeats, progress), smoothed over time, with no training and no GPU. Its weights are in
`src/classifier/weights.json`. Replay numbers on synthetic days test the pipeline; they are not evidence about real
users. The roadmap is in [docs/ProActive_Agent_Implementation_Plan.md](docs/ProActive_Agent_Implementation_Plan.md).

</details>

## Research

SAIP starts from **PRISM**, which decides when to speak with a fixed price for each mistake: interrupting when no
help was wanted, or staying quiet when it was. We tested two ways of making that decision depend on how the person is
doing right now:

- **State-aware costs** (in the app today): the stuck score changes the prices. Interrupting deep focus costs more,
  and missing someone who is clearly stuck costs more. The score also decides when the model is asked at all.
- **State fusion** (on `dev`): the model is asked at every moment, and the stuck score is added as a second piece of
  evidence inside the model's probability. The data decides how much the person's behaviour counts next to what the
  model reads on screen.

What we found, comparing both with PRISM on the same model answers and at the same recall:

- **What the model sees matters most.** Adding window titles raised how well the model ranks stuck moments (AUROC)
  from 0.63 to 0.88. On ProactiveBench's real recorded sessions, Platt calibration gave 74.3% F1 at 69.6% precision,
  against 57.5% precision for always speaking.
- **Changing the costs made no consistent difference.** At the same recall, state-aware costs were not clearly better
  than PRISM's fixed costs, with or without state fusion.
- **State fusion won on synthetic users.** On ten new simulated people, at 80% recall it interrupted **20.6%** of
  focused moments against **29.4%** for PRISM, and its offers were more often right (34.0% against 26.7%). It passed
  every condition of a success rule we fixed before testing.
- **On real people the gain went away.** On two team members' own self-labelled days, the activity logs could barely
  tell being stuck from normal browsing. SAIP was careful (it spoke twice, both times when help was wanted, and never
  during focused work) but caught only 2 of the 15 moments when help was wanted.
- **AI judges are not a substitute for the person.** Scored against three LLM judges, the model looked almost perfect
  (AUROC 0.998). Scored against the person's own labels, the same answers reached 0.59.

The code, the pre-registered analysis plans and the full write-ups are on the
[`dev`](https://github.com/vignesh-kumar-v/SAIP/tree/dev) branch, starting with
[Evaluation_Summary.md](https://github.com/vignesh-kumar-v/SAIP/blob/dev/docs/Evaluation_Summary.md).
The earlier comparisons are in [docs/PRISM_Comparison.md](docs/PRISM_Comparison.md) and
[docs/Less_Timid_Results.md](docs/Less_Timid_Results.md).

## Known limits

- Only macOS has been run on a real machine; Windows and Linux are tested with unit tests only.
- The stuck score reacts mostly to circling between windows, so focused work across two or three windows can read as
  stuck, and so can testing SAIP itself.
- Browsers and some apps expose no page text, so screen text is often empty there.
- A small local model (for example a 9B one) will sometimes pick the wrong tool. Approval and the limits above keep
  that harmless, but answers vary.
- DuckDuckGo search uses its public HTML page, which is unofficial and can change or rate-limit.
- On two people's real working days, SAIP was careful but caught few of the moments where help was wanted. Reading
  activity in the browser better is the next step. See [docs/Evaluation_Summary.md](docs/Evaluation_Summary.md).
- On Windows, ActivityWatch records browser tabs without their URL, so the stuck score cannot tell coding in a
  browser notebook from watching a video or chatting with an AI.
- `aw-buckets-export.json`, a real ActivityWatch export, is git-ignored on purpose: it is personal data.

## License

SAIP is released under the **[MIT License](LICENSE)**. It covers all of the team's own work in this repository: the
Python code in `src/`, the dashboard source in `frontend/`, the tests, scripts, documentation and the SAIP logo.

It does not cover third-party work. The dashboard build in `src/saip/ui/dist/` bundles open-source packages and the
Geist fonts, which keep their own licenses (MIT, ISC, 0BSD and SIL Open Font License 1.1). ActivityWatch,
ProactiveBench, the Python packages SAIP installs and the language models are not included here and stay under their
own licenses. All of them, with the notices they require, are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

© 2026 Barath Suresh, Vigneshkumar Venugopal and Varshini Muniswaran<br>
Developed as a course project for CSE 576: Topics in NLP, Fall 2026, at Arizona State University.<br>
Course instructor: Dr. Vivek Gupta.

---

<p align="center">
  <a href="docs/State_Aware_Interruption_Formulas.md">Formulas</a> ·
  <a href="docs/ProActive_Agent_Implementation_Plan.md">Roadmap</a> ·
  <a href="docs/UI_SETUP.md">Dashboard and tray notes</a> ·
  <a href="https://github.com/vignesh-kumar-v/SAIP/tree/dev">Research (dev)</a>
</p>

<p align="center"><sub>MIT License · Built for CSE 576: Topics in NLP at Arizona State University · Builds on ProactiveAgent and PRISM</sub></p>
