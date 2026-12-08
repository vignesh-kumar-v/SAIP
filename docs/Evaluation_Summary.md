# SAIP evaluation: every test, in one place

Each row links to the document with the full method, numbers and limits. Model throughout: Qwen3.5 9B
(`qwen3.5:9b-q8_0`), not fine-tuned. "PRISM's gate" is PRISM's decision rule (Fu et al., ICLR 2026) with its best
calibration on our data, not PRISM's fine-tuned model.

## The question

Does using the user's behavioural state make an assistant's interruptions better timed than a gate that relies on
the language model alone (PRISM's)? "Better" means: at the same recall, fewer interruptions of focused work and more
offers that were wanted.

## What was tested

| # | Evaluation | Data and labels | Rule fixed in advance? | Result | Document |
|---|---|---|---|---|---|
| 1 | November comparison | 1,000 synthetic test ticks; generator labels | no | SAIP 27.8% vs PRISM 16.2% F1 at default costs, **no difference at matched recall**; model too timid to test the flow claim | `PRISM_Comparison.md` |
| 2 | ProactiveBench (round 0) | 353 moments from real recorded sessions; annotator labels | no | model signal real (AUROC 0.71); SAIP's state signal cannot run (no telemetry) | `PRISM_Comparison.md` §7 |
| 3 | Round 1: making the model less timid | 4 × 1,000 dev, 3 × 1,000 test ticks; generator labels | **yes** | titles: AUROC 0.634 → 0.881; Platt calibration: ProactiveBench F1 44.7% → 74.3%; **state-aware costs do not beat PRISM at matched recall** | `Less_Timid_Results.md` |
| 4 | Round 2: state as evidence | 2 × 1,000 ticks on 10 new synthetic people; generator labels | **yes** | **met on all four conditions**: at 80% recall, 20.6% vs 29.4% of focused moments interrupted, precision 34.0% vs 26.7%; beats the classifier alone too | `Less_Timid_Results.md`, Round 2 |
| 5 | LLM-judge evaluation | 295 moments from one person's real activity; majority of 3 LLM judges, checked on 30 moments | no | 4 positives; SAIP 2 offers, both right, PRISM 2 extra on focused moments; intervals touch zero; tests round-1 SAIP | `Real_Data_Judge_Results.md` (branch `eval/real-judge`) |
| 6 | **Real-data study** | 1,431 moments over 3 real days of one person; **their own labels**, fingerprinted before scoring | **yes** | **not met**: every signal near chance (AUROC 0.55–0.59); 97% of stuck time was in the browser, where the classifier cannot tell activities apart on Windows | `Real_Data_Results.md` |

## What the evidence supports

1. **Window titles and calibration with a shift are what make a zero-shot model usable** (rounds 1 and 2, and
   ProactiveBench on real people).
2. **On the kind of work our generator models (desktop coding), using the user's state as evidence in the decision
   beats a state-blind gate** at the recall a useful assistant needs (round 2, fresh people, rule fixed in advance).
   Using the state as cost slopes or as a hard trigger does not.
3. **That advantage did not appear on one person's real, self-labelled days**, which were almost entirely browser
   work (study 6). The classifier's view of browser work on Windows is the likely bottleneck.
4. **How the labels are made changes the conclusion.** LLM-judge labels made the model look near-perfect (AUROC
   0.998, study 5); the person's own labels put it near chance (0.59, study 6). Evaluations whose labels come from
   models reading the same logs overstate how well stuckness can be detected.

## How the evaluations were kept honest

- Settings chosen on dev people; each test set scored once.
- Comparisons at matched recall, with bootstrap intervals over user-days or 30-minute blocks.
- Selection rules and success criteria committed before the results existed (rounds 1 and 2, study 6); the real
  participant's labels fingerprinted and committed before any model saw their days.
- A method chosen after seeing test results (round 2) was tested on new people.
- No calibration fitted on real data; every negative result reported.

## Not done

- A study with several participants, outside the team.
- PRISM's fine-tuned model inside our pipeline (tried on ProactiveBench only, branch `feature/proactivebench-eval`).
- The browser fixes suggested by study 6 (`Real_Data_Results.md`, "What would fix it").
