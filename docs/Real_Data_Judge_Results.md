# SAIP on real data: one person's own labels, with LLM judges as a check

## In short

We took about two weeks of one person's real computer activity (recorded by ActivityWatch) and picked 300 moments
from it. For every moment, the person said whether they were stuck and whether they would have wanted, and
accepted, an offer of help right then. Three AI models ("judges") labelled the same moments, as PRISM does.

Then we ran SAIP's own model (Qwen 3.5 9B) on every moment and compared ways of deciding when to speak:

* **SAIP**: a cheap stuck detector (the classifier) first, then the model, then SAIP's state-aware gate.
* **PRISM's gate**: the model at every moment, then PRISM's fixed-cost gate.
* **SAIP with state fusion**: the stuck score mixed into the model's probability (a teammate's later design).

**Results, against the person's own labels (15 "should speak" moments out of 295):**

1. **SAIP is careful.** It spoke twice, both times correctly, and never interrupted focused work. PRISM's gate
   caught the same two moments but also interrupted two focused moments.
2. **Both miss most moments when the person wanted help: each caught 2 of 15.** About half of those moments were
   not coding at all (comparing products, looking things up, planning). In activity logs they look like ordinary
   browsing, so neither the classifier nor the model can tell.
3. **The LLM judges were not a good stand-in for the person.** They found only 3 of the person's 15 moments. Scored
   against the judges, SAIP looked much better (F1 67%) than it is against the person (F1 24%).
4. **State fusion could not be tested fairly.** It has to learn its weights from labelled moments, and 15 are too
   few: learned on some days and tested on others, it did no better than PRISM. An optimistic check (learned and
   scored on the same moments) hints that it could help with more data.

This is one person over about two weeks: a pilot, not proof.

## Why this evaluation

Earlier evaluations of SAIP used synthetic people from our own generator, or ProactiveBench, whose recorded
sessions are text that SAIP's classifier cannot read (see `PRISM_Comparison.md` and `Less_Timid_Results.md`).
Nothing had measured SAIP on a real person's real activity. A live user study was not possible before the
deadline, so we labelled recorded activity afterwards: first with LLM judges, as PRISM does, then by the person
themselves on every moment. The person's labels are the truth here; the judges are reported as a comparison.

## What we did

### 1. Picking moments from real activity

* **Source:** one person's ActivityWatch export, 4 Nov to 5 Dec 2026 (window in front, keyboard and mouse activity,
  idle time; terminal commands from 12 Nov). Moments come from 12 days.
* **300 moments**, at least five minutes apart so no two moments show the same stretch of time:
  * **193 at random** from all active time. These describe an ordinary day.
  * **107 from moments SAIP's classifier flagged** as possibly stuck. Being stuck is rare, so a purely random sample
    would hold few stuck moments to measure.
* **For each moment, two texts:**
  * the **five minutes before** it: exactly the summary SAIP's model reads (apps, window titles, typing rate);
  * the **two minutes after** it: shown only to the labellers (person and judges), so they can tell a short pause
    from a real struggle. SAIP never sees the future.
* **Left out:**
  * moments whose front app is on SAIP's private-apps list;
  * moments where SAIP itself was on screen: its dashboard ("SAIP · possibly stuck"), its pop-ups, or a terminal
    running `saip run`. In a first test, one judge read SAIP's own "possibly stuck" title as evidence the person
    was stuck, and SAIP's model would see the same title. Those 89 moments were set aside.
* Secrets are masked in all texts.

### 2. The person's own labels

The person labelled every moment on a simple web page, in two rounds (30 moments, then the other 265), seeing the
same text as the judges and never the judges' answers or which half a moment came from. For each moment:

* their state: stuck, focused, distracted, on a break, or other;
* **need_help**: would a short, well-timed offer of help have been useful right then?
* **would_accept**: if it had popped up, would they have accepted it rather than dismissed it?

A moment is **"should speak"** when need_help AND would_accept are both yes (PRISM's definition). That gives **15
moments**: 6 in the flagged half and 9 in the random half. Three more moments were stuck but help would not have
been accepted (for example, a coding agent was already working on the problem); those count as "stay quiet".

### 3. Three AI judges

* **The judges**, all on Google Cloud Vertex AI:
  * `gemini-4-argon` (Google)
  * `gemini-4-hydrogen` (Google)
  * `gpt-oss-120b` (OpenAI's open model, hosted by Google)
* They answer the same three questions; a moment is a judge positive when at least two of the three say need_help
  AND would_accept.
* **How the judges were chosen.** We tested candidates on five moments first. Claude Opus 5.5 could not be used
  (zero quota). DeepSeek V4.1 Flash called ordinary back-and-forth between Claude (the chat app) and the code editor
  "stuck" on four of five moments, against the person's answers, so it was dropped. gpt-oss-120b made the same
  mistake until we added one sentence to the definition of stuck ("switching between an AI chat assistant and an
  editor, document or browser page is normal work, not circling"). Those five moments are left out of all results.

**Judges against the person, on all 295 moments:**

| | State agrees | "Should speak" agrees | Person's 15 moments found | False "stuck" calls |
|---|---|---|---|---|
| **Majority of the 3 judges** | 47% | 95% (kappa 0.19) | **3 of 15** | 1 |
| gemini-4-argon | 46% | 95% | 3 of 15 | 2 |
| gemini-4-hydrogen | 53% | 95% | 3 of 15 | 2 |
| gpt-oss-120b | 32% | 71% | 6 of 15 | 83 |

* **95% agreement on "should speak" is misleading**: almost every moment is "stay quiet", so agreeing on those is
  easy. The judges found only 3 of the 15 moments that mattered.
* **The judges see what SAIP's model sees** (titles and activity), so they miss the same things: a person comparing
  products or looking something up for twenty minutes looks, in the logs, like someone browsing.
* On the first 30 moments, which were picked to include all of the judges' stuck calls, the judges looked better
  (90% agreement, kappa 0.52). Labelling every moment showed the misses.

### 4. SAIP's model on every moment

* **The model:** SAIP's model, `qwen3.5:9b-q8_0` served with Ollama on a Colab GPU, the same model and quantisation
  SAIP runs with day to day.
* **The input:** the five-minute summary only, never the minutes after or any labels.
* **The questions:** SAIP's two questions, "does this person need help?" (p_need) and "would they accept an offer?"
  (p_accept).
* **Saved once, reused:** every gate below runs on the same saved answers.
* **What the model did not get:** typed text and on-screen text are not in the ActivityWatch export, so the model
  saw apps, titles and activity only.

### 5. Comparing the gates

**Both gates use one formula for the bar the model's p_accept must clear:**

> speak when p_accept ≥ τ, with τ = C_FA / (C_FA + p_need × C_FN)

* C_FA is the cost of a false alarm (interrupting for nothing), C_FN the cost of a miss.
* **PRISM's gate:** asks the model at every moment, with fixed costs.
* **SAIP:** asks the model only when the classifier's stuck score reaches its trigger, and its costs shift with
  that score (a higher score makes a miss more costly and an interruption less so).
* **SAIP with state fusion** (teammate's branch `state-fusion`, commit `0d4e190`): no trigger; the stuck score goes
  into the probability itself, p = sigmoid(w · logit(p_model) + v · stuck_score + b), with w, v and b learned from
  labelled moments. To keep it fair, the weights for each day are learned on the other 11 days only.

**Scoring:** SAIP's configured costs 1 : 2, plus PRISM's other ratios; PRISM's metrics (recall, precision,
false-alarm share, F1) plus **focused moments interrupted**; 95% ranges from re-drawing the 12 days at random
2,000 times. The scoring code is SAIP's existing comparison tool (`llm.compare`).

## Results

295 moments scored (104 flagged, 191 random; the five judge-test moments left out). Truth: the person's labels,
15 "should speak", 195 focused.

### Do SAIP's parts spot the moments?

| Ranking quality (AUROC; 1.0 = perfect, 0.5 = guessing) | Classifier stuck score | Model p_need | Model p_accept |
|---|---|---|---|
| Against the person's 15 moments | 0.64 | 0.59 | 0.66 |
| (Against the judges' 4, for comparison) | 0.93 | 0.998 | 0.96 |

* **The classifier's trigger let the model see only 6 of the 15** moments: the most SAIP can ever catch is 40%.
  The other 9 looked calm in activity terms.
* Against the judges, both parts looked nearly perfect. That is because the judges and the model read the same text
  and agree with each other, not because the model reads the person well.

### Speak or stay quiet (SAIP's configured costs, 1 : 2)

| System | Spoke | Right | Wrong | Recall | Precision | F1 | Focused moments interrupted |
|---|---|---|---|---|---|---|---|
| PRISM's gate, every moment | 4 | 2 | 2 | 13% | 50% | 21% | 2 of 195 |
| **SAIP: classifier + state-aware gate** | **2** | **2** | **0** | 13% | **100%** | **24%** | **0** |
| PRISM's gate behind SAIP's classifier | 2 | 2 | 0 | 13% | 100% | 24% | 0 |
| SAIP's gate without the classifier | 3 | 2 | 1 | 13% | 67% | 22% | 1 |
| Always speak | 295 | 15 | 280 | 100% | 5% | 10% | 195 |

**SAIP minus PRISM, 95% range over re-drawn days:** F1 +0 to +10 points; focused moments interrupted −2.6 to 0
points. SAIP is never worse at these costs, but the ranges touch zero.

* **Both gates caught the same two moments**, the person fighting build errors in an IDE.
* **With higher miss costs (1 : 4)** PRISM's gate speaks 11 times and catches 3 (precision 27%, F1 23%); SAIP speaks
  6 times and catches 2 (precision 33%, F1 19%). Spending more interruptions buys PRISM one more catch.
* **Against the judges' labels** the same decisions score F1 67% (SAIP) and 50% (PRISM). The gap between those
  numbers and the ones above is the cost of trusting judge labels.

### An ordinary day (random half only)

On the 191 random moments (9 "should speak", 125 focused):

* SAIP **never spoke**, so it caught none of the 9 and interrupted none of the 125.
* PRISM's gate spoke at 1% of moments and interrupted **2 of 125 focused moments**, also catching none of the 9.

### State fusion

| Fair test (weights learned on other days) | PRISM's gate (Platt) | SAIP fused |
|---|---|---|
| Ranking (AUROC) | 0.47 | 0.41 |
| At 30% recall: precision / focused interrupted | 6.2% / 31% | 6.3% / 30% |
| At 50% recall: precision / focused interrupted | 5.8% / 53% | 6.0% / 62% |
| At 80% recall | never reached | never reached |

* **No gain.** At 50% recall fused interrupted focused work more (+5 to +12 points); at 30% the two tie.
* **Why:** with one or two "should speak" moments per day, the learned weights swing from day to day (the
  stuck-score weight v ranged from −0.97 to +1.36, so on some days it counted against being stuck).
* **Optimistic check** (weights learned and scored on all 295 moments, so it flatters fusion): the weights are
  sensible (w 0.98, v +0.69), and to catch 8 of the 15 moments the fused score has to speak 44 times (precision
  18%), against 106 for the model alone and 117 for the classifier alone. That hints that combining the two signals
  helps, but it needs more data, or weights learned elsewhere, to test properly.
* On synthetic people the same design beat PRISM's gate (`Less_Timid_Results.md`, round 2).

### Calibration

* **The main rows use the model's raw probabilities,** which is SAIP as installed (no calibration file).
* **Platt scaling, learned on the other days,** made both gates silent at the configured costs: with 5% of moments
  needing help, calibration pushes every probability below the bar.

## What it means

1. **SAIP keeps its main promise: it does not interrupt focused work.** On real data it spoke twice in about two
   weeks of moments, both times correctly. That benefit comes from the classifier in front of the model; PRISM's
   gate behind the same classifier does the same.
2. **SAIP's real weakness is recall.** It caught 2 of the 15 moments the person wanted help. Moments where someone is
   stuck on research, admin or planning do not change typing or switching patterns, so the classifier never wakes
   the model, and the model, reading only titles, does not see a struggle either. Typed text and screen text, which
   live SAIP has but this export lacks, may help here; that is untested.
3. **LLM judges are not enough to evaluate a proactive assistant.** They read the same evidence as the system and
   miss the same moments, which makes the system look far better than it is (F1 67% against the judges, 24% against
   the person). PRISM-style judge labelling should be checked against the person on a full sample, not a sample
   built from the judges' own calls.
4. **State fusion is undecided on real data.** It needs more labelled moments than one person's two weeks give.

## Limitations

* **Few positives.** 15 "should speak" moments; the SAIP-versus-PRISM difference rests on two interruptions, and
  the ranges touch zero.
* **One person, about two weeks.** It says how SAIP does for this person, not for everyone.
* **Labelled afterwards, from text.** The person labelled from the same five-minutes-before and two-minutes-after
  text, days or weeks later, not in the moment.
* **Choices made on test moments.** The judge instructions were adjusted once using five moments; those are left
  out.
* **The model saw less than SAIP does live:** no typed text or screen text.
* **Sampling.** Half the sample came from flagged moments; the random-half numbers describe an ordinary day.
* **Not comparable row for row with PRISM's published Table 1:** different data, labels and model.

## Running it again

The code is in `src/realjudge/`. The data and all outputs stay under `data/my-aw/`, which git ignores because it
holds window titles and the person's labels.

```bash
pip install -e ".[judge]"                       # the Vertex AI judge SDKs
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=your-project-id     # the project that runs the judges (or pass --project)

python -m realjudge prepare --export data/my-aw/aw-buckets-export.json   # 1. pick moments
python -m realjudge prompt --id m001                                     #    see exactly what a judge reads
python -m realjudge judge                                                # 2. three judges on Vertex AI
python -m realjudge votes                                                #    majority labels + agreement
python -m realjudge checksheet                                           # 3. page to label ~30 moments yourself
python -m realjudge checksheet --rest --md data/my-aw/self-check-2.md --sheet data/my-aw/self-check-2.csv
                                                                         #    ...then every moment not yet labelled
python -m realjudge checkscore --sheet data/my-aw/self-check-answers.csv,data/my-aw/self-check-2-answers.csv
python -m realjudge model                                                # 4. SAIP's model (endpoint in private.toml)
python -m realjudge score --self-check data/my-aw/self-check-answers.csv,data/my-aw/self-check-2-answers.csv
                                                                         # 5. all gates and tables
```

* Every step saves as it goes and resumes if interrupted.
* With the person's labels on every moment, `score` uses them as the truth and reports the judges' labels second.
* Judge answers record which version of the instructions they were given, so answers to different instructions
  never mix.

**Cost of this run:** about 1.14 million input and 464,000 output tokens across the three judges (Google Cloud
credits); about 15 minutes of a Colab L4 GPU for SAIP's model.

## Privacy

* **Window titles went to Google Cloud.** The judges read window titles, and they run on Vertex AI in the person's
  own project; the open model is hosted by Google there too.
* **Not sent:** moments with private apps in front; secrets (masked); typed text (never part of the export).
* **Nothing in git:** the export, moments, judge answers and the person's labels and notes are all under the
  ignored `data/` folder.
