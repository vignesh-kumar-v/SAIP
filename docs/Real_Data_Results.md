# Real-data study: results

Results of the study planned in `Real_Data_Study.md` (with its two amendments). Labels fingerprint:
`Real_Data_Fingerprints.md`, committed before any model was run on real data.

## In short

**On one participant's real, self-labelled working days, the pre-registered test was not met.** Neither SAIP nor
PRISM's gate told stuck moments apart from the rest much better than chance (ranking AUROC 0.55 to 0.59), and neither
reached the 50% and 80% recall at which the test is defined. The results that held on synthetic people (round 2:
state as evidence beats PRISM's gate) do not transfer to these days.

Exploratory diagnostics point to a concrete reason: **92% of the participant's activity, and 97% of their stuck time,
was inside a web browser.** On Windows, ActivityWatch records a browser's tab title but not its URL, so SAIP's
classifier, which was designed and tested on desktop editors and terminals, sees coding in Colab, studying from
YouTube and chatting with an AI as the same thing: "browser". Imprecise labels were not the main cause.

## What was run

| | |
|---|---|
| Participant | P1 (one team member; see Amendment 2) |
| Main days | 2, 3 and 4 December 2026: 20.1 active hours, labelled 1 to 3 days later |
| Labels | 205 stuck minutes in 24 spells; 940 focused minutes; the rest unmarked |
| Older day (separate) | 17 November 2026: 9.0 active hours, 35 stuck minutes in 6 spells, labelled 18 days later |
| Moments scored | 1,431 on the main days, 542 on the older day (one per minute of scored time) |
| Model | Qwen3.5 9B (`qwen3.5:9b-q8_0`), thinking off, on a Kaggle T4; titles on (primary) and off |
| Calibration | the round-1 and round-2 files, fitted on the synthetic dev people; nothing fitted on real data |
| Intervals | 2,000 resamples of 30-minute blocks (75 blocks on the main days) |

The real days were imported with `python -m realdata import`; the reports are from `python -m llm.compare
--block-minutes 30`, exactly as fixed in the protocol.

## Primary result: main days, titles on

**Ranking of stuck moments** (AUROC; 0.5 = guessing):

| Signal | P1's real days | Fresh synthetic people (round 2) |
|---|---|---|
| Classifier alone | 0.552 | 0.805 |
| Model alone | 0.592 | 0.886 |
| SAIP fused | 0.586 | 0.908 |

**The pre-registered test** (SAIP fused against PRISM's gate at matched 50% and 80% recall): **not met.** Neither
system reaches 50% recall at any miss cost the search allows, so the comparison cannot be made ("never reaches", as
the protocol says to report it). At 30% recall, SAIP fused speaks at 360 moments with 14.4% precision, against a base
rate of 11.7%; PRISM's gate cannot reach 30%.

**At the configured costs (1 : 2)** the calibration fitted on synthetic people does not transfer: PRISM's gate, SAIP's
round-1 gate and every other model-based gate never speak. SAIP fused speaks 56 times with 8.9% precision, below the
base rate.

**Classifier alone**, the baseline added for this study, reaches 50% and 80% recall only by speaking at 44% and 71% of
moments, with precision near the base rate (13.6% and 13.2%).

## Secondary results

**Titles off (main days).** The same picture: AUROC classifier 0.552, model 0.554, fused 0.515. At matched 30% and 50%
recall, SAIP fused and PRISM's gate do not differ significantly (e.g. at 50%: precision −8.9 to +5.9 points, flow
interruptions −2.0 to +14.3 points). At 80% recall SAIP fused is slightly worse than the classifier alone.

**Older day (17 November, analysed separately).** AUROC between 0.48 and 0.57 with titles and without, except
the model alone without titles (0.31). Without titles, at 30%
recall, SAIP fused interrupts far fewer focused moments than PRISM's gate (−53 to −37 points), but that day the model's
ranking runs backwards (AUROC 0.31), so this reflects PRISM's gate failing rather than SAIP succeeding; with one day,
labelled 18 days later, it is not evidence either way.

**Cost slopes.** State-aware against fixed costs, both on the fused probability: no consistent difference, as on the
synthetic people.

## Exploratory diagnostics (chosen after the result was seen)

`scripts/real_diagnostics.py`, main days, titles on. These explain the result; they do not replace it.

**1. Not one bad day.** AUROC per day: classifier 0.60, 0.48, 0.67; model 0.51, 0.61, 0.61; fused 0.52, 0.58, 0.65.

**2. Almost everything happened in the browser.**

| Category in front (as the classifier sees it) | Moments | Stuck moments | Share of all stuck |
|---|---|---|---|
| Browser, documents | 1,317 | 163 | 97% |
| Other apps (including games) | 114 | 5 | 3% |
| Code editor or terminal | 0 | 0 | 0% |

None of the participant's time registered as an editor or terminal, although they spent much of it coding and
debugging in browser-based notebooks. On Windows the window watcher records a browser tab's title but not its URL,
and the classifier tells web work, video and AI chat apart by URL (it was built on macOS, where the URL is present).
Its features (time in editors, terminal failures, circling between work surfaces) therefore have almost nothing to
work with. The model, with tab titles, ranks slightly better but still near chance: tab titles alone do not show that
someone is stuck.

**3. Not mainly the labels.** Counting every moment within 5 minutes of a stuck spell as stuck (to allow for the
5-minute rows and labelling from memory) barely changes the ranking: classifier 0.600, model 0.598, fused 0.605.

**4. Equal speaking budgets.** Speaking at the top 10% of moments by each signal catches 4 (classifier), 9 (model) and
8 (fused) of the 24 stuck spells, with 10.5%, 13.3% and 15.4% precision against 11.7% for speaking at random. A trace of
signal in the model, but nothing a user would notice.

## What this means

1. **The synthetic results describe the work our generator models, not this person's work.** Our synthetic people code
   in desktop editors and terminals; this participant worked almost entirely in a browser. The classifier, and with it
   every system that uses the stuck score, is blind to that kind of work on Windows.
2. **Labels matter more than any gate.** On another person's real data, labelled by LLM judges that read the same
   activity summaries as SAIP's model (branch `eval/real-judge`, `Real_Data_Judge_Results.md`), the same model ranked
   the judges' positives almost perfectly (AUROC 0.998). Against a person's own memory of being stuck it ranks at
   0.59. Labels produced by LLMs from the same logs agree with LLM predictions from those logs; that is not evidence
   that either detects real stuckness.
3. **Detecting real stuckness from activity logs alone remains open.** Synthetic and LLM-judged evaluations overstate
   how well it works.

## What would fix it (future work, not tested here)

- Record URLs on Windows and Linux with ActivityWatch's browser extension (`aw-watcher-web`) and merge them into the
  window stream, so web work, video and AI chat can be told apart.
- Treat browser-based work surfaces (Colab, Kaggle, Overleaf, online IDEs) as work, like editors.
- Add browser-centred work to the synthetic generator, so the synthetic tests cover it.
- A study with more participants, outside the team, labelling the same evening.

None of these was tried on these days: a fix designed after seeing the result and tested on the same days would not be
an unbiased test.

## Limits

- One participant, a team member who knew the hypothesis, labelling their own days 1 to 3 days later.
- Labels at 5-minute resolution, from memory.
- One model. Calibration from synthetic people, as fixed in advance.
- Windows only; the URL limitation is specific to how ActivityWatch's window watcher works there.

## Reproducing

Data and outputs stay off GitHub (they hold window titles). With the participant's files:

```
python -m realdata import --export … --labels … --participant P1 --dates 2026-12-02,2026-12-03,2026-12-04 --out data/real
python -m realdata import --export … --labels … --participant P1 --dates 2026-11-17 --out data/real-older
python -m llm replay --data data/real --split real --all-ticks --stride 60 --max-assess 1000000 --titles --out real_titles.jsonl --calibration scratch.json
python -m llm.compare real_titles.jsonl --calibration titles_every.json --saip-calibration titles_behind.json \
    --fused-calibration titles_fused.json --block-minutes 30
python scripts/real_diagnostics.py real_titles.jsonl --data data/real --every titles_every.json --fused titles_fused.json
```

The same commands without `--titles` (and with the `default_*` calibrations) give the no-titles results; with
`--data data/real-older`, the older day.
