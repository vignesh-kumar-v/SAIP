# SAIP on real data: an evaluation with LLM judges

## In short

We took about two weeks of one person's real computer activity (recorded by ActivityWatch), picked 300 moments
from it, and asked three AI models ("judges") to say, for each moment, whether the person was stuck and whether a
desktop assistant should have offered help. The person then labelled 30 of the moments themselves, and the judges
agreed with them 90% of the time on whether the assistant should speak.

Then we ran SAIP's own model (Qwen 3.5 9B) on every moment and compared two ways of deciding when to speak:

* **SAIP**: a cheap stuck detector (the classifier) first, then the model, then SAIP's state-aware gate.
* **PRISM's gate**: the model at every moment, then PRISM's fixed-cost gate.

**Result.** SAIP would have offered help twice, both times at moments the person confirmed they were stuck and
would have welcomed help, and it never interrupted focused work. PRISM's gate caught the same two moments but also
interrupted two focused moments. The improvement comes from SAIP's stuck detector in front of the model, not from
its state-aware cost formula: PRISM's formula placed behind the same detector does exactly as well. With only four
"should speak" moments in the sample, this is a pilot result on one person, not proof.

## Why this evaluation

Earlier evaluations of SAIP used synthetic people from our own generator, or ProactiveBench, whose recorded
sessions are text that SAIP's classifier cannot read (see `PRISM_Comparison.md` and `Less_Timid_Results.md`).
Nothing had measured SAIP on a real person's real activity. A user study was not possible before the deadline, so
we followed PRISM's own approach to labelling: let several LLM judges label each moment and take the majority vote.
To make sure the judges could be trusted, the person also labelled a sample themselves.

## What we did

### 1. Picking moments from real activity

* **Source:** one person's ActivityWatch export, 4 Nov to 5 Dec 2026 (window in front, keyboard and mouse activity,
  idle time; terminal commands from 12 Nov). Moments come from 12 days.
* **300 moments**, at least five minutes apart so no two moments show the same stretch of time:
  * **193 at random** from all active time. These describe an ordinary day.
  * **107 from moments SAIP's classifier flagged** as possibly stuck. Being stuck is rare, so a purely random sample
    would hold almost no stuck moments to measure.
* **For each moment, two texts:**
  * the **five minutes before** it: exactly the summary SAIP's model reads (apps, window titles, typing rate);
  * the **two minutes after** it: shown only to the judges, so they can tell a short pause from a real struggle.
    SAIP never sees the future.
* **Left out:**
  * moments whose front app is on SAIP's private-apps list;
  * moments where SAIP itself was on screen: its dashboard ("SAIP · possibly stuck"), its pop-ups, or a terminal
    running `saip run`. In a first test, one judge read SAIP's own "possibly stuck" title as evidence the person
    was stuck, and SAIP's model would see the same title. Those 89 moments were set aside.
* Secrets are masked in all texts.

### 2. Three AI judges

* **The judges**, all on Google Cloud Vertex AI:
  * `gemini-4-argon` (Google)
  * `gemini-4-hydrogen` (Google)
  * `gpt-oss-120b` (OpenAI's open model, hosted by Google)
* **What each judge answers:**
  * the person's state: stuck, focused, distracted, on a break, or other;
  * **need_help**: would a short, well-timed offer of help be useful right now?
  * **would_accept**: would the person accept it rather than dismiss it?
* The judges never see which half of the sample a moment came from, or SAIP's stuck score.
* **The label:** as in PRISM, a moment is **"should speak"** when at least two of the three judges say need_help
  AND would_accept.

**How the judges were chosen.** We tested candidate judges on five moments first:

* **Claude Opus 5.5** could not be used: the project's quota for it was zero.
* **DeepSeek V4.1 Flash** called ordinary back-and-forth between Claude (the chat app) and the code editor "stuck"
  on four of five moments. The person confirmed they were not stuck at any of them, so it was dropped.
* **gpt-oss-120b** made the same mistake at first. We added one sentence to the definition of stuck ("switching
  between an AI chat assistant and an editor, document or browser page is normal work, not circling"). After that
  it matched the person on all five moments.

Those five test moments are left out of all the results below, because they were used to make these choices.

### 3. Checking the judges against the person

The person labelled 30 moments themselves on a simple web page:

* They saw the same text as the judges, without the judges' answers.
* The moments were:
  * the 4 moments all judges called stuck;
  * 11 moments only one judge called stuck;
  * 15 random moments nobody called stuck.

| | State agrees | "Should speak" agrees | Person's stuck moments caught | False "stuck" calls |
|---|---|---|---|---|
| **Majority of the 3 judges** | 63% | **90%** (kappa 0.52) | 3 of 4 | 1 |
| gemini-4-argon | 63% | 90% | 3 of 4 | 1 |
| gemini-4-hydrogen | 63% | 90% | 3 of 4 | 1 |
| gpt-oss-120b | 33% | 57% | 3 of 4 | 12 |

* **The majority label is usable.** It agrees with the person 90% of the time on whether to speak, which is the
  label the gates are scored on.
* **gpt-oss-120b on its own is unreliable:** it calls stuck far too often. But it is always outvoted by the two
  Gemini judges, so it barely affects the majority.
* **Most state disagreements are minor:** a break read as focused, music read as focused rather than distracted.
* **The three important misses:**
  * **A stuck moment nobody could see:** the person was stuck planning a trip, but the logs only show a YouTube
    video playing.
  * **Debugging read as stuck:** the person was debugging steadily (a command failing repeatedly, log file open);
    the judges read the repeated failures as stuck.
  * **Stuck, but help not wanted:** the person was stuck but would not have accepted help, because a coding agent
    was already working on the problem.

### 4. SAIP's model on every moment

* **The model:** SAIP's model, `qwen3.5:9b-q8_0` served with Ollama on a Colab GPU. This is the same model and
  quantisation SAIP runs with day to day.
* **The input:** the five-minute summary only, never the minutes after or the judges' labels.
* **The questions:** SAIP's two questions:
  * "does this person need help?" (p_need)
  * "would they accept an offer?" (p_accept)
* **Saved once, reused:** the answers were saved, and both gates were then run on the same saved answers.
* **What the model did not get:** typed text and on-screen text are not in the ActivityWatch export, so the model
  saw apps, titles and activity only.

### 5. Comparing the two gates

**Both gates use one formula for the bar the model's p_accept must clear:**

> speak when p_accept ≥ τ, with τ = C_FA / (C_FA + p_need × C_FN)

* C_FA is the cost of a false alarm (interrupting for nothing).
* C_FN is the cost of a miss (staying quiet when help was needed).

**How they differ:**

* **PRISM's gate:** asks the model at every moment, with fixed costs.
* **SAIP:** asks the model only when the classifier's stuck score reaches its trigger, and its costs shift with
  that score (a higher score makes a miss more costly and an interruption less so).

**How they were scored:**

* Costs are SAIP's configured 1 : 2. PRISM's other ratios (1:4, 1:1, 1.2:1) were also checked.
* The metrics are PRISM's: recall, precision, false-alarm share (wrong offers out of all offers) and F1. We added
  one more: **focused moments interrupted**.
* The 95% ranges come from re-drawing the 12 days at random 2,000 times.
* The scoring code is SAIP's existing comparison tool (`llm.compare`), unchanged from the synthetic experiments.

## Results

295 moments were scored: 104 flagged and 191 random, with the five test moments left out. The judges marked
**4 moments as "should speak"**, all of them among the flagged moments. They called 158 moments focused.

### Do SAIP's parts spot the stuck moments?

| Ranking quality (AUROC; 1.0 = perfect, 0.5 = guessing) | Classifier stuck score | Model p_need | Model p_accept |
|---|---|---|---|
| Against the judges' 4 "should speak" moments | 0.93 | 0.998 | 0.96 |

* All 4 "should speak" moments passed the classifier's trigger, so the stuck detector never blocked one.
* (Against the looser label "at least one judge said stuck", the AUROCs are 0.65 and 0.61. That label is mostly
  gpt-oss-120b's unreliable calls.)

### Speak or stay quiet (SAIP's configured costs, 1 : 2)

| System | Spoke | Right | Wrong | Recall | Precision | F1 | Focused moments interrupted |
|---|---|---|---|---|---|---|---|
| PRISM's gate, every moment | 4 | 2 | 2 | 50% | 50% | 50% | 2 of 158 |
| **SAIP: classifier + state-aware gate** | **2** | **2** | **0** | 50% | **100%** | **67%** | **0** |
| PRISM's gate behind SAIP's classifier | 2 | 2 | 0 | 50% | 100% | 67% | 0 |
| SAIP's gate without the classifier | 3 | 2 | 1 | 50% | 67% | 57% | 1 |
| Always speak | 295 | 4 | 291 | 100% | 1% | 3% | 158 |

**SAIP minus PRISM, 95% range over re-drawn days:**

* F1: **+0 to +30 points**
* False-alarm share: −100 to 0 points
* Focused moments interrupted: −3.0 to 0 points

SAIP is never worse, but each range touches zero.

**Moment by moment:**

* **Both gates spoke at the two moments the person confirmed** as stuck and wanting help (fighting Spring Boot
  errors in IntelliJ).
* **Neither gate spoke at the other two judge positives.** The person said they would have declined help at one
  (the coding agent was already on it) and were focused at the other. So, against the person's own answers, SAIP
  spoke exactly when it should have.
* **PRISM's gate also spoke at two random moments** the judges called focused.

**With higher miss costs (1 : 4):**

| System | Spoke | Caught (of 4) | Precision | F1 |
|---|---|---|---|---|
| PRISM's gate, every moment | 11 | 3 | 27% | 40% |
| SAIP | 6 | 3 | 50% | 60% |

### An ordinary day (random half only)

On the 191 random moments, which describe ordinary active time:

* SAIP **never spoke**.
* PRISM's gate spoke at 1% of moments, interrupting **2 of 88 focused moments**.

### Calibration

* **The main rows above use the model's raw probabilities,** which is SAIP as installed (no calibration file).
* **We also tried Platt scaling,** fitted for each day on the other days only. It made both gates silent: with only
  about 1% of moments needing help, calibration pushes every probability below the bar.
* With this little data, the uncalibrated model works better.

## What it means

1. **SAIP's main promise holds on this real data: it does not interrupt focused work.** It spoke twice in about two
   weeks of moments, both times correctly.
2. **The benefit comes from the classifier in front of the model.** PRISM's gate behind the same classifier scores
   the same as SAIP. So the supported claim is "a cheap stuck detector in front of the model prevents needless
   interruptions", not "SAIP's state-aware cost formula beats PRISM's". This matches the earlier synthetic result,
   where the two gates tied.
3. **Both parts of SAIP rank real stuck moments near the top** (AUROC 0.93 and 0.998 against the judges' label).

## Limitations

* **Few positives.** Four "should speak" moments; the SAIP-versus-PRISM difference rests on two interruptions. The
  confidence ranges touch zero.
* **One person, about two weeks.** It says SAIP works for this person, not for everyone.
* **Labels come from AI judges.** They were checked against the person on 30 moments (90% agreement on whether to
  speak), but they are not the person's own labels throughout.
* **Choices made on the test moments.** The judge instructions were adjusted once and the third judge was chosen
  using five moments; those moments are left out of the results.
* **Some stuck moments are invisible in activity logs** (the trip-planning moment looked like watching YouTube).
* **The model saw less than SAIP does live:** no typed text or screen text, which the export does not hold.
* **Sampling.** Half the sample came from flagged moments. Whole-sample rates over-represent them; the random-half
  numbers describe an ordinary day.
* **Not comparable row for row with PRISM's published Table 1:** different data, labels and model.

## Running it again

The code is in `src/realjudge/`. The data and all outputs stay under `data/my-aw/`, which git ignores because it
holds window titles.

```bash
pip install -e ".[judge]"                       # the Vertex AI judge SDKs
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=your-project-id     # the project that runs the judges (or pass --project)

python -m realjudge prepare --export data/my-aw/aw-buckets-export.json   # 1. pick moments
python -m realjudge prompt --id m001                                     #    see exactly what a judge reads
python -m realjudge judge                                                # 2. three judges on Vertex AI
python -m realjudge votes                                                #    majority labels + agreement
python -m realjudge checksheet                                           # 3. page for your own labels
python -m realjudge checkscore --sheet ~/Downloads/self-check.csv        #    judges vs you
python -m realjudge model                                                # 4. SAIP's model (endpoint in private.toml)
python -m realjudge score                                                # 5. both gates, all tables
```

* Every step saves as it goes and resumes if interrupted.
* Judge answers record which version of the instructions they were given, so answers to different instructions
  never mix.

**Cost of this run:**

* About 1.14 million input and 464,000 output tokens across the three judges (Google Cloud credits).
* About 15 minutes of a Colab L4 GPU for SAIP's model.

## Privacy

* **Window titles went to Google Cloud.** The judges read window titles, and the judges run on Vertex AI in the
  person's own project; the open model is hosted by Google there too.
* **Not sent:**
  * moments with private apps in front;
  * secrets (masked);
  * typed text (never part of the export).
* **Nothing in git:** the export, moments, judge answers and the person's labels are all under the ignored `data/`
  folder.
