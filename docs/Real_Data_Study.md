# Real-data study: SAIP on real, self-labelled working days

Everything SAIP has been shown to do so far was measured on synthetic people from our own generator, which also
writes the labels, and our classifier was tuned on that same generator. This study removes that bias: real people,
real ActivityWatch data, and labels written by each person about their own day, before any model sees it.

**This file is the plan. It was written and committed before any real data was collected or scored. The analysis
below is what will be run; anything added later is reported as exploratory.**

---

## Part A: For participants

### What you do

1. **Work as normal for two or three days** with ActivityWatch running. Do real work you'd do anyway: coding,
   writing, studying, debugging. Do **not** run SAIP itself during these days (it could make offers and change
   what you do). ActivityWatch alone is enough.
2. **Each evening, label that day** with the labelling page (about 10 to 15 minutes).
3. **At the end, send two files** to whoever runs the analysis: your ActivityWatch export and your labels file.

### Before the first day (5 minutes)

1. ActivityWatch must be running with three watchers: **window**, **AFK** and **input**. The input watcher records only
   key and click *counts*, never what you type. It does not start by itself:
   - Open the ActivityWatch tray icon → **Modules** → tick **aw-watcher-input**.
   - Check: open <http://localhost:5600> → **Raw Data**. You should see buckets starting `aw-watcher-window`,
     `aw-watcher-afk` and `aw-watcher-input`, with recent events. If you have SAIP installed, `saip doctor` checks
     this for you.
2. Pick your participant code: **P1, P2, P3…** (agree on these as a team). Never use your name.
3. Optional: if you use SAIP's terminal hooks, leave them on. They are recorded and reported, not required.

### Each evening: label the day (10 to 15 minutes)

1. Export your data: open <http://localhost:5600> → **Raw Data** → **Export all buckets as JSON**. Or, in a terminal:
   - macOS / Linux: `curl -s http://127.0.0.1:5600/api/0/export -o aw-buckets-export.json`
   - Windows PowerShell: `Invoke-WebRequest http://127.0.0.1:5600/api/0/export -OutFile aw-buckets-export.json`
2. Open `tools/label.html` from the SAIP folder in your browser (double-click it). Nothing leaves your computer:
   the page reads the file locally.
3. Enter your code, load the export, and pick today.
4. Go through the day from start to end. Click a row, shift-click (or drag) to the end of a stretch, then:
   - **Stuck (S):** you were trying to make progress on something and weren't, for about two minutes or more:
     repeating attempts, hunting for a fix, rereading the same thing, or unsure what to do next.
   - **Focused (F):** you were making steady progress and would not have wanted to be interrupted.
   - Leave everything else unmarked: routine work you'd not mind being interrupted in, breaks, browsing, messages.
5. Tick **"I have gone through this whole day and marked every time I was stuck."** Only ticked days are used.
6. Click **Download labels file**. Keep the newest one (it holds all your days); next evening load it again under
   "Continue an earlier labels file".

**Rules that keep the labels honest:**
- Label each day **the same evening** (or the next morning at the latest), while you still remember it.
- Mark from your memory of what you were doing, not from guessing what SAIP would think. If you can't remember a
  stretch, leave it unmarked.
- **Don't look at any SAIP output for your days** (offers, scores, reports) until the analysis is finished.
- Don't edit labels after you've sent them.

### At the end: send your files

Send `aw-buckets-export.json` and `saip-labels-P#.json` to the person running the analysis, privately (not on
GitHub, not in a group chat). Window titles can be private. You can ask for titles to be **redacted** by keyword
(any window whose title contains a word you list is blanked) or **dropped** entirely. Dropped titles mean your days
are used only in the no-titles analysis.

---

## Part B: Analysis plan (fixed before data)

### Data

- **Included:** every day a participant marked as reviewed, with at least **2 hours** of active (not AFK) time.
  No day is excluded for any other reason, and never because of its labels or results.
- **Import:** `python -m realdata import --export … --labels … --participant P#` per person. The importer records
  each labels file's SHA-256. **The fingerprints (`python -m realdata summary`) are committed to the repository
  before any model is run**, so the labels provably did not change after scoring.
- **Labels:** stuck = positive. Focused = "flow" for the flow-interruption metric. Unmarked time on a reviewed day
  counts as not stuck and not flow.

### Runs

- Model: Qwen3.5 9B (`qwen3.5:9b-q8_0`), thinking off, as in rounds 1 and 2.
- Every scored tick at a **60-second stride**, no cap:
  `python -m llm replay --data data/real --split real --all-ticks --stride 60 --max-assess 1000000 --titles`
  (primary) and the same without `--titles` (secondary).
- **No calibration is fitted on real data.** Every calibration is the round-1/round-2 one, fitted on the synthetic
  dev people: `titles_every.json`, `titles_behind.json`, `titles_fused.json` (and `default_*` without titles).
  The code refuses to fit on real people.

### Systems compared (same model answers for all)

1. PRISM's gate: Platt-calibrated probabilities, fixed costs, every tick.
2. **SAIP fused:** the stuck score inside the calibration, default costs and slopes, every tick.
3. SAIP fused with fixed costs (ablation of the cost slopes).
4. SAIP round 1: classifier trigger + state-aware costs.
5. **Classifier alone:** speak when the stuck score passes a threshold. No model.
6. Always speak.

### Primary test

Titles on. SAIP fused against PRISM's gate, each tuned to the same recall, at **50% and 80% recall**. SAIP fused
is better if, at **both** recalls, the 95% interval for **flow ticks interrupted** lies below zero **and** the one for
**precision** lies above zero. All four must hold; because every condition must pass, no multiple-comparison
correction is needed.

Intervals: 2,000 bootstrap resamples of **30-minute blocks** (`--block-minutes 30`). With a handful of people,
whole days are too few units to resample; 30-minute blocks keep neighbouring ticks together.

### Secondary analyses (all reported, whatever they show)

1. SAIP fused against the **classifier alone**, same criteria: does the model add anything on real data?
2. The same comparisons without titles.
3. Ranking of stuck moments (AUROC): fused probability, model alone, classifier alone.
4. Ablation: state-aware against fixed costs, both fused.
5. SAIP round 1 against PRISM's gate, as in the earlier rounds.
6. Per participant: the same table for each person separately (descriptive; no intervals).

### Minimum data

The primary test is run only if the included days hold at least **40 labelled stuck minutes** in total. Below that,
all comparisons are reported as descriptive only, with no claim of a difference. A matched recall a system cannot
reach is reported as "never reaches".

### Known limits (stated in the paper whatever the results)

- **Participants know the hypothesis.** They are team members. The labelling is blind to SAIP's output and the
  definitions are fixed, but expectation bias can't be ruled out. Participants from outside the team, following the
  same protocol, are welcome and reported separately.
- **Few people, few days.** Results describe these people; intervals are wide.
- **Self-report from memory**, at 2- or 5-minute resolution, labelled the same evening.
- **Labels are about being stuck, not about wanting help.** p_accept still has no direct label.
- **One model.**

### Commands, once the files are in

```
python -m realdata import --export P1/aw-buckets-export.json --labels P1/saip-labels-P1.json --participant P1
# … one line per participant (add --redact "word,word" or --no-titles if they asked)
python -m realdata summary            # commit the fingerprints it prints BEFORE the next step
python -m llm replay --data data/real --split real --all-ticks --stride 60 --max-assess 1000000 --titles \
    --out real_titles.jsonl  --calibration scratch.json --resume
python -m llm replay --data data/real --split real --all-ticks --stride 60 --max-assess 1000000 \
    --out real_default.jsonl --calibration scratch.json --resume
python -m llm.compare real_titles.jsonl  --calibration titles_every.json  --saip-calibration titles_behind.json \
    --fused-calibration titles_fused.json  --block-minutes 30 > report_real_titles.txt
python -m llm.compare real_default.jsonl --calibration default_every.json --saip-calibration default_behind.json \
    --fused-calibration default_fused.json --block-minutes 30 > report_real_default.txt
```

About 8 active hours a day at a 60-second stride is about 480 ticks and 960 model calls per day: roughly 10 to 15
minutes of GPU per participant-day on a T4.

## Related data that could not be used

The public labelled Active Window Tracking dataset (Beerepoot, 2024: one person, four weeks, labelled by task) has
window titles only, no typing or AFK streams, and labels tasks rather than being stuck, so neither our classifier
nor the stuck label can be applied to it.

---

## Amendment 1: days already recorded, labelled afterwards (6 December 2026, 00:30 MST)

**Written before any real data was imported or scored.** Everything above still applies except where this section
changes it.

**Why.** There is not enough time before the deadline to record new days. Everyone's ActivityWatch has been running
for weeks, so the study uses days **already recorded**, labelled afterwards with the same page and the same
definitions.

**Which days.**
- **Main analysis:** recent days (1 December onward) that the participant remembers, labelled **within 4 days** of the
  day. The importer records each day's labelling delay automatically (the time between the end of the day and the
  moment the labels file was saved), and every report lists it.
- **Older day (optional):** at most **one** earlier day per participant, chosen because it is clearly remembered,
  chosen **before** any scoring, and labelled with the same rules. Older days are analysed **separately**
  (`data/real-older`) and never pooled with the main days, because memory after weeks is weaker and a person may
  label from what the timeline shows rather than from what they remember, which would favour SAIP.
- Labelling instructions for an older day: mark only stretches you genuinely remember; leave anything uncertain
  unmarked, even if the timeline "looks" stuck.

**What counts as work.** Any task the person was trying to get done at the computer: coding, writing, studying
(including from videos), configuring or modding software. Leisure is left unmarked.

**SAIP on screen.** Past days may include time when SAIP was running. The importer always blanks window titles that
mention SAIP (its dashboard, its pop-ups, `saip run`), so the model cannot read SAIP's own verdict. The switching to
and from those windows remains, which is a small bias in SAIP's favour on those days; it is reported.

**Unchanged.** The definitions, the reviewed-day rule, the 2-hour minimum, the systems, the primary test, the
secondary analyses, the 40-stuck-minute minimum (for the main analysis), 30-minute blocks, the rule that no
calibration is fitted on real data, and the commitment of the labels fingerprints before any model run.

**Commands under this amendment** (per participant; dates are that person's own):

```
python -m realdata import --export P1/aw-buckets-export.json --labels P1/saip-labels-P1.json --participant P1 \
    --dates 2026-12-02,2026-12-03,2026-12-04 --out data/real
python -m realdata import --export P1/aw-buckets-export.json --labels P1/saip-labels-P1.json --participant P1 \
    --dates 2026-11-17 --out data/real-older
```

The older days are scored with the same commands as the main days, with `--data data/real-older`, and reported in a
separate table.


## Amendment 2: one participant (7 December 2026, before any scoring)

Only P1's labels were complete in time, so the real-data analysis covers P1 alone: the main days (2, 3 and 4
December) and, separately, the older day (17 November). This was decided because of the deadline, before any real
day was scored. Labels from other participants that arrive later are not added to these results. With one person,
the results are a single-participant case study and are reported as such.
