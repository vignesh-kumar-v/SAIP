# Making the model less timid: experiments

The model answers "needs help" at about 10% almost everywhere, so the gate rarely speaks and SAIP's main claim
(fewer interruptions during flow) cannot be tested (see `PRISM_Comparison.md`, sections 6.4 and 7.3). This note
lists what was added to address that, the runs to do, and the rule for picking the final setting. **The rule is
fixed here, before any result is seen, so that the test numbers stay honest.**

## The two problems

1. **Scale.** The answers are too low. Temperature scaling can only stretch or squash them around 0.5; it cannot
   move them all up. This is fixed by **Platt scaling**, which adds a shift. It needs no new model calls.
2. **Ranking.** The model separates stuck from not-stuck worse than the classifier (AUROC 0.615 against 0.778).
   No calibration can fix this. It needs better input: **window titles**, or a **prompt** that says what being
   stuck looks like.

A third limit is not the model's: the classifier's **trigger** passes only 43% of stuck ticks to the model.

## What was added

| Change | Where | Model calls needed? |
|---|---|---|
| Platt scaling (`--method platt`; a calibration file now may hold `need_bias`, `accept_bias`) | `llm/calibration.py` | No: refit from saved rows |
| `python -m llm fit ROWS --out CAL [--triggered-only]`: fit a calibration from saved rows | `llm/__main__.py` | No |
| A second prompt, `stuck`, that describes the signs of being stuck, focused and distracted (`--prompt stuck`, or `[llm] prompt = "stuck"`) | `llm/prompts.py` | Yes |
| `--titles` on `llm replay`: show the model window titles, without a second config file | `llm/__main__.py` | Yes |
| `--trigger-scale` on `llm.compare`: a lower trigger, e.g. 0.8 (needs `--all-ticks` rows) | `llm/compare.py` | No |
| An interval for the matched-recall comparison | `llm/compare.py` | No |
| `llm replay` saves each row as it goes and `--resume` continues after a dropped connection; it will not overwrite a file unless asked | `llm/replay.py` | – |
| Rows record their prompt and title setting; reports warn if a file mixes them | replay, compare, ProactiveBench | – |
| Fixed "last input -3s ago" in the summary (input still being recorded now counts as 0 s) | `llm/context.py` | – |

The live app is unchanged unless `prompt = "stuck"` or `include_titles = true` is set in `private.toml`. An old
calibration file still loads and behaves exactly as before.

**A caution about the `stuck` prompt.** Its signs are written from what stuck work generally looks like, not from
the generator's code. But the generator was built on similar ideas, so a gain on synthetic data could partly be
the prompt describing the generator. That is why the ProactiveBench run (real recorded people) is part of the
plan: a prompt that only helps on synthetic data must not be presented as an improvement.

## Runs

Each `--all-ticks` replay of 1,000 ticks is about 2,000 model calls: about 30 minutes on the Colab GPU. Every
run below is on the **dev** people until the last step.

### Step 1: four dev runs (about 2 hours of GPU)

```
python -m llm replay --split dev --all-ticks --max-assess 1000 --out dev_default.jsonl      --calibration scratch.json
python -m llm replay --split dev --all-ticks --max-assess 1000 --out dev_stuck.jsonl        --calibration scratch.json --prompt stuck
python -m llm replay --split dev --all-ticks --max-assess 1000 --out dev_titles.jsonl       --calibration scratch.json --titles
python -m llm replay --split dev --all-ticks --max-assess 1000 --out dev_stuck_titles.jsonl --calibration scratch.json --prompt stuck --titles
```

If the connection drops, run the same command again with `--resume`. `scratch.json` does not matter: the rows
store the raw answers, and calibration is fitted afterwards. If time is short, do `dev_titles` and `dev_stuck`
first.

### Step 2: score each dev run (no model, seconds each)

For each file `X` from step 1:

```
python -m llm fit dev_X.jsonl --out X_every.json                      # PRISM's calibration: every tick
python -m llm fit dev_X.jsonl --out X_behind.json --triggered-only    # SAIP's calibration: past the trigger
python -m llm.compare dev_X.jsonl --calibration X_every.json --saip-calibration X_behind.json
python -m llm.compare dev_X.jsonl --calibration X_every.json --saip-calibration X_behind.json --trigger-scale 0.8
python -m llm.compare dev_X.jsonl --calibration X_every.json --saip-calibration X_behind.json --trigger-scale 0.6
```

For the default run, also score it with temperature scaling, to show what Platt changed:

```
python -m llm fit dev_default.jsonl --out default_every_T.json --method temperature
python -m llm fit dev_default.jsonl --out default_behind_T.json --method temperature --triggered-only
python -m llm.compare dev_default.jsonl --calibration default_every_T.json --saip-calibration default_behind_T.json
```

These are dev numbers, fitted and scored on the same people. They are for choosing, not for the paper's
headline.

### Step 3: choose (the rule, fixed now)

1. **Input** (prompt and titles): the run with the **highest model AUROC** ("model p_need" on the third line of
   the report). Ranking is what calibration cannot fix, so it decides. If two are within 0.02, take the simpler
   one (default prompt before stuck; titles off before on).
2. **Trigger scale** (1.0, 0.8 or 0.6), for that input: the **highest SAIP F1** at the default costs, as long as
   SAIP's "flow hit" stays below PRISM's. Otherwise 1.0.
3. **Calibration**: Platt, unless the ProactiveBench check in step 5 shows it does worse than temperature
   scaling on held-out groups.
4. Costs stay at 1 : 2 and the slopes at their defaults. They were set before any data was seen, and changing
   them now would need its own justification.

### Step 4: the test run (about 1 hour of GPU, once)

Rerun both the November setting and the chosen one on the test people, with the same code, so the only
difference is the setting. Calibrations come from the **dev** rows.

```
python -m llm replay --split test --all-ticks --max-assess 1000 --out test_default.jsonl --calibration scratch.json
python -m llm replay --split test --all-ticks --max-assess 1000 --out test_chosen.jsonl  --calibration scratch.json  [--prompt stuck] [--titles]

# November setting: temperature scaling, trigger 1.0
python -m llm.compare test_default.jsonl --calibration default_every_T.json --saip-calibration default_behind_T.json
# chosen setting: its dev calibrations, its trigger scale
python -m llm.compare test_chosen.jsonl --calibration CHOSEN_every.json --saip-calibration CHOSEN_behind.json --trigger-scale S
```

Report both, whatever they show. If the chosen setting does no better on test, that is the result.

### Step 5: the real-data check (about 10 minutes of GPU)

```
python -m llm.proactivebench report pb_rows.jsonl --method platt                       # November answers, Platt: no model
python -m llm.proactivebench run --pa PATH/TO/ProactiveAgent --out pb_stuck.jsonl --prompt stuck --method platt
```

ProactiveBench calibrates leave-one-group-out, so these are held-out numbers. Compare the AUROC and the gate's
precision and recall with the November run (`PRISM_Comparison.md`, section 7.2). `--titles` has no meaning there:
the events are sentences. ProactiveBench has no stuck score, so this checks the prompt and the calibration, not
the trigger or the state-aware costs.

## Running it on Colab itself

Over the tunnel, the laptop has to stay awake for 30 minutes per run and a dropped tunnel stops the run. It is
simpler to run the replay in the same Colab notebook as Ollama, against `localhost`:

```
!git clone -b less-timid https://github.com/vignesh-kumar-v/SAIP && cd SAIP && pip install -q -r requirements.txt -e .
!cd SAIP && python scripts/generate_dataset.py
```

and a `private.toml` in the `SAIP` folder with:

```toml
[llm]
base_url = "http://127.0.0.1:11434/v1"
model = "qwen3.5:9b-q8_0"
reasoning_effort = "none"
```

No key is needed on `localhost`. Download the `.jsonl` files at the end (Colab's disk is wiped when the session
ends), then do steps 2 and 3 on the laptop: they need no model.

---

# Round 2: putting the user's state into the probability

## Why a second round

The first test (above) found that window titles make the model rank stuck moments better than the classifier
(0.881 against 0.778 on the test people), and that Platt scaling fixes the model's timidity on ProactiveBench's
annotated moments. It also found that SAIP's state-aware **costs** did not beat PRISM's fixed costs at matched recall,
and that the hard trigger now holds SAIP back: it passes only 43% of stuck ticks to a model that ranks better than it.

Round 2 changes how the state signal is used, not the data. The test people of round 1 have now been seen, so round
2 is judged on **new people (21 to 30)** that nobody has fitted or looked at.

## The change: fused calibration

Instead of a hard trigger in front of the model and costs that move with the stuck score, the stuck score goes into
the calibration as a second input:

    p_cal = sigmoid(w * logit(p_model) + v * s + b)        fitted on the dev people (`llm fit --method fused`)

The model's answer and the classifier's score are two kinds of evidence (what is on the screen; how the person
behaves), and one logistic regression weighs them. The gate is unchanged. The model is asked at every sampled tick.

**Dev results, cross-validated leave-one-person-out** (titles on; `docs` numbers, not for the headline):

| Matched recall | System | Offers | Precision | Flow ticks interrupted |
|---|---|---|---|---|
| 50% | PRISM's gate (Platt, every tick) | 95 | 52.6% | 5.1% |
| 50% | SAIP fused | 69 | 71.0% | 1.5% |
| 80% | PRISM's gate (Platt, every tick) | 320 | 24.1% | 29.6% |
| 80% | SAIP fused | 240 | 32.1% | 19.7% |

Without titles the gap was larger (at 50% recall: 38.6% of flow ticks interrupted by PRISM's gate, 3.3% by SAIP
fused). The ranking (AUROC) of the fused probability was 0.893 against 0.870 for the model alone and 0.854 for the
classifier alone.

**What did not help:** with the stuck score inside the probability, the state-aware cost slopes made no difference
(every alpha from 0 to 3.3 and beta from 0 to 1.4 gave flow interruptions within 1 point at matched recall). The
state signal helps as evidence, not as a cost multiplier. The slopes stay at their defaults and fixed costs are
reported beside them as an ablation.

## The rule for the fresh test (fixed before any fresh result is seen)

Calibrations come from the dev rows of round 1 and are not changed after this point:

| File | Fitted with | Used for |
|---|---|---|
| `titles_every.json` | `llm fit dev_titles.jsonl` (Platt, every tick) | PRISM's gate, titles |
| `titles_behind.json` | `llm fit dev_titles.jsonl --triggered-only` | SAIP with trigger (round 1), titles |
| `titles_fused.json` | `llm fit dev_titles.jsonl --method fused` | SAIP fused, titles |
| `default_every.json`, `default_behind.json`, `default_fused.json` | the same, from `dev_default.jsonl` | no titles |

**Primary comparison.** Titles on, fresh people. SAIP fused (default costs and slopes) against PRISM's gate (Platt,
every tick), each tuned to the same recall, at **50% and 80% recall**. SAIP fused is better if, at both recalls, the
95% interval over resampled user-days for **flow ticks interrupted** lies below zero and the one for **precision**
lies above zero. Anything else is reported as it comes out.

**Secondary.**
1. The same comparison without titles (the private setting: no window titles leave the machine).
2. AUROC of the fused probability against the model alone and the classifier alone.
3. Ablation: state-aware against fixed costs, both on the fused probability (expected: no difference).
4. Round 1's systems on the same fresh people, for continuity.

**Fairness.** PRISM's gate gets its best version: Platt scaling fitted on every dev tick. Both systems see the same
model answers and the same miss-cost search. The only difference is whether the stuck score enters the probability.

**Limits that stay true.** Synthetic people and labels; one model; no acceptance label (p_accept is fitted on the
stuck label). SAIP fused asks the model at every sampled tick, which in the live app means a model call on a timer
rather than only past the trigger: more calls, which a local model makes affordable.

## Runs (about 1 hour of GPU)

```
python scripts/generate_dataset.py --users 30          # people 1-20 come out byte-identical; adds 21-30
python -m llm fit dev_titles.jsonl  --out titles_fused.json  --method fused
python -m llm fit dev_default.jsonl --out default_every.json
python -m llm fit dev_default.jsonl --out default_behind.json --triggered-only
python -m llm fit dev_default.jsonl --out default_fused.json --method fused
python -m llm replay --split fresh --all-ticks --max-assess 1000 --out fresh_titles.jsonl  --calibration scratch.json --resume --titles
python -m llm replay --split fresh --all-ticks --max-assess 1000 --out fresh_default.jsonl --calibration scratch.json --resume
python -m llm.compare fresh_titles.jsonl  --calibration titles_every.json  --saip-calibration titles_behind.json  --fused-calibration titles_fused.json
python -m llm.compare fresh_default.jsonl --calibration default_every.json --saip-calibration default_behind.json --fused-calibration default_fused.json
```
