# Making the model less timid: results of rounds 1 and 2

Results of the experiments planned in `Less_Timid_Experiments.md`.

**In short.** Round 1: window titles and Platt calibration make the model far better, but SAIP's state-aware cost
slopes do not beat PRISM's gate. Round 2: putting the user's stuck score into the probability instead does beat
PRISM's gate on ten new people, on a success rule fixed before testing: at 80% recall it interrupts focused work
about 30% less (20.6% against 29.4% of flow moments) with higher precision (34.0% against 26.7%). Model: Qwen3.5 9B (`qwen3.5:9b-q8_0`) on a Colab
T4 GPU, thinking off. Background: `PRISM_Comparison.md`.

## The problem

In the November comparison the model said "needs help" at about 10% almost everywhere, so both gates rarely spoke.
SAIP's main claim, that state-aware costs cut interruptions during focused work, could not be tested: neither gate
interrupted more than 0.4% of flow moments.

## What we did

1. **Added four ways to make the model less timid** (code and tests on this branch):
   - **Platt scaling**: calibration that can shift the model's answers up, not only stretch them.
   - **Window titles** shown to the model (`--titles`).
   - **A "stuck" prompt** that describes the signs of being stuck, focused and distracted (`--prompt stuck`).
   - **A lower classifier trigger** (`--trigger-scale`), scored on saved answers.
   Also: runs save each answer as they go and resume after a dropped connection, rows record their settings, and
   the "last input -3s ago" bug is fixed.
2. **Fixed the rule for choosing a setting before any result was seen** (`Less_Timid_Experiments.md`, step 3):
   best model ranking (AUROC) on the dev people, simpler setting on a near-tie, then the trigger.
3. **Ran four settings on the dev people** (1,000 ticks each), applied the rule, then **ran the test people once**:
   the November setting, the chosen setting, and one setting marked exploratory.
4. **Checked on real people** with ProactiveBench (353 annotated moments from recorded sessions).

## Choosing on the dev people

| Setting | Model AUROC | SAIP F1 at default costs |
|---|---|---|
| Default prompt | 0.655 | 36.2% |
| Stuck prompt | 0.718 | 34.6% |
| **Titles** | **0.870** | 42.1% |
| Stuck prompt + titles | 0.865 | 56.6% |

Classifier AUROC on dev: 0.854. Titles and stuck + titles were within 0.02, so the rule took the simpler one:
**default prompt + titles**. Lower triggers raised F1 but SAIP's flow interruptions stayed above PRISM's, so the rule
kept **trigger 1.0**. Calibration: **Platt**, confirmed by the ProactiveBench check below.

## Test results (held-out people, 1,000 ticks, 70 user-days)

| Setting | Model AUROC | PRISM's gate: offers, precision, F1 | SAIP: offers, precision, F1 | SAIP − PRISM, F1 (95% CI) |
|---|---|---|---|---|
| November (no titles, temperature) | 0.634 | 11, 72.7%, 16.2% | 19, 78.9%, 28.0% | +2.0 to +21.8 |
| **Chosen: titles + Platt** | **0.881** | 21, 90.5%, 34.9% | 26, 76.9%, 35.1% | −10.0 to +11.3 |
| Stuck + titles (exploratory) | 0.848 | 58, 58.6%, 46.6% | 37, 73.0%, 43.2% | −10.7 to +3.6 |

Classifier AUROC on test: 0.778.

**At matched recall** (PRISM's miss cost tuned until it reaches SAIP's recall), SAIP minus PRISM:

| Setting | F1 | Flow ticks interrupted |
|---|---|---|
| November | −4.6 to +4.8 | −0.4 to +0.0 |
| Chosen: titles + Platt | −10.9 to +9.6 | −0.3 to +0.8 |
| Stuck + titles (exploratory) | −9.9 to +8.1 | −1.2 to +0.5 |

## ProactiveBench check (real people, annotators' "help needed", calibration fitted leave-one-group-out)

| Setting | AUROC | Offers | Precision | Recall | F1 (95% CI) |
|---|---|---|---|---|---|
| Default prompt, temperature (= November) | 0.713 | 25 | 84.0% | 30.4% | 44.7% (39.1–51.0) |
| **Default prompt, Platt** | 0.713 | 79 | 69.6% | 79.7% | **74.3% (66.7–81.6)** |
| Stuck prompt, Platt | 0.659 | 45 | 71.1% | 46.4% | 56.1% |
| Always speak | – | 120 | 57.5% | 100% | 73.0% |

## What the results show

**Worked:**
- **Window titles.** On people the model never saw during fitting, its ranking of stuck moments rose from 0.634 to
  0.881, now better than the classifier (0.778). Both gates roughly doubled their F1.
- **Platt scaling.** On real annotated people it turned a gate that almost never spoke (25 offers, F1 44.7%) into one
  that matches always-speak on F1 with clearly higher precision (69.6% against 57.5%). It also gave better-calibrated
  probabilities on both ProactiveBench label sets.
- **The November result reproduced exactly** (16.2% against 28.0% F1), so the code changes did not move the baseline.

**Did not work:**
- **SAIP's state-aware gate no longer beats PRISM's gate once the model is good.** With titles they tie at default
  costs, and at matched recall PRISM's gate is slightly more precise.
- **The hard trigger now holds SAIP back.** It passes only 43% of stuck ticks to a model that ranks better than the
  trigger does. It helped a weak model; it caps a strong one.
- **The flow-interruption claim is not supported at matched recall** in any test setting. In the exploratory stuck +
  titles run SAIP interrupted flow less at the same base costs (0.7% against 2.5%), but it also caught fewer stuck
  moments; matched for recall, the difference disappears. A dev result that suggested otherwise did not hold up.
- **The stuck prompt does not transfer to real people.** On ProactiveBench's annotator labels it lowered the ranking
  (0.713 to 0.659) and made calibration unstable, so its gain on synthetic data was at least partly the prompt
  describing our generator. The selection rule had already excluded it.

# Round 2: the user's state as evidence

## What changed

Round 1 showed that the stuck score was being used in the wrong place. The hard trigger stops the model from being
asked at all, and it passes only 43% of stuck ticks to a model that now ranks better than the trigger. The cost
slopes only move the bar. Round 2 puts the stuck score into the probability itself:

    p = sigmoid(w * logit(p_model) + v * s + b)        fitted on the dev people (`llm fit --method fused`)

The model's answer (what is on the screen) and the classifier's stuck score (how the person behaves) are weighed by
one logistic regression. The model is asked at every sampled moment; the gate and its costs are unchanged.

## How it was tested

The round-1 test people had been seen, and this method was chosen after seeing them, so it was judged on **ten new
people (21 to 30)**. The generator seeds each person-day by ID, so people 1 to 20 come out byte-identical and earlier
results are unaffected. The success rule was written into `Less_Timid_Experiments.md` before any fresh result
existed: with titles, at **both 50% and 80% recall**, SAIP fused must interrupt flow less **and** be more precise
than PRISM's gate, each with a 95% interval (resampling user-days) that excludes zero. Calibrations were fitted on
the dev answers from round 1 and not changed afterwards. PRISM's gate got its best version: Platt scaling fitted on
every dev tick, the same model answers, the same search for its miss cost.

Run: 1,000 ticks per setting, 113 user-days, 10% stuck, Qwen3.5 9B on a Kaggle T4. The reports were re-scored
independently from the saved answers and matched line for line.

## Results on the fresh people

**Titles on (the primary test): the rule is met.**

| Matched recall | | PRISM's gate | SAIP fused | Difference, 95% interval |
|---|---|---|---|---|
| 50% | Precision | 56.7% | **68.9%** | +2.9 to +21.9 |
| 50% | Flow ticks interrupted | 4.8% | **2.7%** | −3.6 to −0.7 |
| 80% | Precision | 26.7% | **34.0%** | +4.4 to +10.3 |
| 80% | Flow ticks interrupted | 29.4% | **20.6%** | −11.2 to −6.5 |

At 30% recall the two did not differ significantly (both speak rarely there). Ranking of stuck moments (AUROC): fused
0.908, the model alone 0.886, the classifier alone 0.805.

**Titles off (secondary): also met, with a caveat.**

| Matched recall | | PRISM's gate | SAIP fused | Difference, 95% interval |
|---|---|---|---|---|
| 50% | Precision | 25.5% | **32.5%** | +0.6 to +13.3 |
| 50% | Flow ticks interrupted | 19.2% | **12.3%** | −11.0 to −2.5 |
| 80% | Precision | 12.7% | **17.0%** | +2.0 to +6.8 |
| 80% | Flow ticks interrupted | 68.8% | **44.4%** | −30.3 to −18.0 |

Without titles the fitted calibration gives the model's answer almost no weight (w = −0.27 against v = +8.06 for the
stuck score), and the fused ranking (0.767) is below the classifier alone (0.805). So this result shows that the
classifier's state signal beats the model alone; it does not show the two combining. With titles they do combine.

**Ablation: state-aware against fixed costs, both on the fused probability.** No consistent effect. With titles, fixed
costs were slightly better at 50% recall (precision −9.6 to −1.1 for state-aware) and no different at 80%; without
titles, state-aware costs were slightly better (flow −3.6 to −1.4 at 50%, −3.4 to −1.4 at 80%). The state signal helps
as evidence in the probability, not as a multiplier on the costs.

**Round 1's design on the same fresh people** (trigger + state-aware costs) behaved as on the round-1 test: at
matched recall no significant difference from PRISM's gate, and it cannot reach 80% recall because the trigger passes
only 49% of stuck ticks.

## What this means

- **SAIP's central idea holds when the state is used as evidence.** A gate that weighs how the person is behaving
  alongside the model's reading of the screen interrupts focused work less than a state-blind gate at the same
  recall, and its offers are more often wanted. The gain is largest at the high recall a useful assistant needs.
- **How the state is used matters more than whether it is used.** As a hard trigger it capped recall; as cost slopes
  it did nothing measurable; as a calibration input it helped.
- **Titles are what let the model contribute.** Without them the best gate is essentially the classifier.

## Limits

- Synthetic people and synthetic labels from our own generator.
- The fused method was chosen after the round-1 test people had been seen; the fresh people and the rule fixed in
  advance are how that was handled.
- One model, Qwen3.5 9B. "PRISM's gate" is PRISM's decision rule with its best calibration on our data, not PRISM's
  fine-tuned model.
- No acceptance label: p_accept is fitted on the stuck label.
- SAIP fused asks the model at every sampled moment, not only past the trigger: more model calls in the live app,
  which a local model makes affordable. The live app is unchanged unless a fused calibration file is installed.
- The fused method could not be checked on ProactiveBench, whose event sentences carry no stuck score.

## Reproducing

The commands are in `Less_Timid_Experiments.md`: steps 1 to 5 for round 1, "Runs" under Round 2 for round 2. Run
outputs (`*.jsonl`, calibration files and
reports) are kept out of the repository; the numbers above come from those reports.
