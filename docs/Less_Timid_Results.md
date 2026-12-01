# Making the model less timid: results of round 1

Results of the experiments planned in `Less_Timid_Experiments.md`. Model: Qwen3.5 9B (`qwen3.5:9b-q8_0`) on a Colab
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

## Next steps: fixing the gate

1. **Put the user's state into the probability instead of the costs.** The trigger and the cost slopes both use the
   classifier's stuck score to override the model. The next version feeds the stuck score into the calibration as a
   second input, so the model's answer (what is on screen) and the stuck score (how the person behaves) are weighed
   together, and the model is asked at every moment instead of only past the trigger. Early dev checks,
   cross-validated by person, are promising, but they are dev numbers and the method was chosen after the test
   people had been seen.
2. **Judge it on new people.** The generator seeds each person by ID, so people 21 to 30 are new and untouched
   (people 1 to 20 come out byte-identical). The success rule will be fixed in `Less_Timid_Experiments.md` before any
   fresh result is seen: at 50% and 80% recall, fewer flow interruptions and higher precision than PRISM's gate,
   with 95% intervals that exclude zero.
3. **Report whatever it shows.** If the new gate wins on new people, that is the gate result. If not, titles and Platt
   scaling remain the main findings, with the state-aware result reported as a tested negative.

The fresh runs need about one hour of GPU and are waiting on Colab's GPU allowance.

## Reproducing

The commands are in `Less_Timid_Experiments.md` (steps 1 to 5). Run outputs (`*.jsonl`, calibration files and
reports) are kept out of the repository; the numbers above come from those reports.
