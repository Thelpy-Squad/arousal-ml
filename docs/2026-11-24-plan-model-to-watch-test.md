# Plan: from the trained model to a field test on the watch

Written 2026-11-24. This is a new plan. It does not edit the older notes in `CLAUDE.md`; where they disagree, this file is newer.

## Revision 2026-11-24 after the repo reading (overrides the sections below where they disagree)

- **Human version:** `~/Work/thelpy/docs/plan.html`. Repo facts with file:line refs: `docs/2026-11-24-repo-recon.md`.
- **Repo facts that change the plan:**
  - The Thelpy watch (Wear OS, Galaxy Watch 8/9) reads only heartbeats, EDA and the accelerometer, which it reduces to one variance value per second.
  - The app rules forbid AI/ML in the app and analysis on the watch, and raw data never leaves the phone. Merging anything needs Wojtek's agreement.
  - There is no "old model" in the repos. Today's detector is a fixed rule: `NaiveStressDetector`, RMSSD + mean HR against a baseline.
  - The app has no arousal/valence sliders and no random surveys.
- **New approach: record first, replay on the laptop.**
  - A test branch records data and adds the sliders and random surveys.
  - The data leaves the phone through the existing debug CSV export.
  - The app's rule, our model, the filters and per-person tuning are all replayed offline on the same recording.
  - Putting the model live in the app (and the parity test) moves to an optional stage 2.
- **Open decision:** the model for the test.
  - A (recommended): a lite model retrained on what the app reads: HR/IBI, beat variability, and motion variance per second at 25 Hz.
  - B: the full model, with the watch recording the gyroscope, PPG, pressure, light and steps.
- **Testers:** 3 team members on 2 watches (two in parallel, then the third).
- **Placement:** the earlier "alerts and survey answers to the cloud" conflicts with the app's rules and is dropped.

## Where we are (2026-11-24)

- **Model:** logistic regression (L1, C=0.1) on 87 `pre_d3` features (150 s before the moment), probability threshold 0.52. Size 14 KB.
- **Held-out test (21 people, run once):** balanced accuracy 0.605, ROC-AUC 0.63. False alarms on calm windows: 67% with high motion, 25% at rest.
- **"Outside the neutral band" idea (step 6, CV only):** worse (0.556), and it does not detect low arousal. It is dropped (`reports/step6_deviation.md`).
- **App filter:** designed, not tested. Simulation page: `review/model-simulator.html` (illustration only, invented signals).

## Definition of done

1. The model runs in the real app, on Maciej's watch and phone, end to end. That covers sensors → features → model → filter → alert or survey → stored log.
2. The on-device output matches Python on the same input (parity test, below).
3. A written test protocol exists **before** the test. Every question has a measure and a pass/fail rule.
4. The test was run and a results report answers the questions below. Wearing the watch with no question to answer does not count.

## Questions the field test must answer

| # | Question | Measure | Data needed |
|---|---|---|---|
| Q1 | Does the device compute the same thing as Python? | Max difference of features and probability on the same recorded windows | Recorded raw windows + both pipelines |
| Q2 | Does exercise while calm cause alerts? | Alerts per hour during and 10 min after exercise, with and without the filter | Scripted exercise sessions |
| Q3 | Does it fire under real stress at rest? | Share of stress sessions with an alert, and the delay | Scripted stress task + real-life surveys |
| Q4 | How often does it bother a calm person? | Alerts per day at rest | Daily wear |
| Q5 | What does it cost in battery? | Battery drop per hour, app with vs without the model running | Two comparable days |
| Q6 | Do the filters help? | Precision and missed stress, for each filter variant on the same log | Shadow log (below) |
| Q7 | Does personalisation help? | Same scores, general vs personalised model, on later days | Shadow log + surveys |

## How we prove that filters and personalisation help (not just assume it)

- **Shadow logging:** the app stores, for every 30-second window, the features, the raw probability and the context (motion, time), plus every survey answer.
- **Offline replay:** filters and personal adjustments are applied afterwards to the same log. Every variant is scored on identical data, so we do not need one week of wear per variant.
  - Variants: no filter, mute only, mute + persistence, all three; general vs personalised.
- **Random surveys:** some surveys are triggered at random times, not only after alerts. Without them we can count false alarms but never missed stress.
- **Limit:** with one person, the evidence holds for that person only. The report presents it as a feasibility test, not as proof for all users.

## Evidence we can get now, before any watch work (offline, cross-validation people only)

- **Personalisation, steps 1–2 (Maciej asked to keep these, 2026-11-24):**
  1. Usual-level features that fill in over time: each person's baseline uses only data from before that moment, not the whole study (today's D3 baseline is retrospective).
  2. After the first N surveys of a person: adjust that person's threshold and the model's constant. Score only their later surveys, in time order, against the general model. Plot the gain for N = 10, 20, 30, 50.
  - Step 3 (retraining all 87 weights per person, pulled towards the general model) is parked: about 120 surveys per person is too few.
- **Activity mute, rough check:** on the dataset, compare precision and recall with and without excluding events that have motion before the moment. This is only a rough check, because the dataset has one 5-minute window per event and no continuous stream.
- **Not testable on the dataset:** persistence (3 of 4 windows) and cooldown need continuous streams. Only the shadow log can test them.

## Phases

| Phase | What | Output |
|---|---|---|
| P0 | **Repo recon** (watch, mobile and web app repos) | Architecture map + gap list |
| P1 | Offline evidence (above), in this repo | Report: does personalisation help on the dataset |
| P2 | Model export: feature spec + coefficients as JSON, feature code ported to the app's language | Parity test fixtures (Q1) |
| P3 | Integration: 30 s sliding windows, watch → phone in batches, filter + shadow log on the phone, survey trigger | Working build on Maciej's devices |
| P4 | Dry run, 1–2 days | Logs arrive, battery and crashes checked |
| P5 | Protocol written, then the field test | Raw logs |
| P6 | Replay + report | Answers to Q1–Q7 |

P1 runs in parallel with P0–P3.

**P0 has to find out:**
- Which watch and OS the app targets (Tizen or Wear OS), and which sensors it reads at what rates. The model needs accelerometer and gyroscope at 50 Hz, heart rate, raw PPG at 25 Hz, and the pedometer.
- How data travels today: watch → phone → backend (AWS?), and what the therapist web app reads.
- **Where the old model runs.** The dataset holds `binaryModelOutput` and surveys triggered by `ML_MODEL`, so the app already runs some model somewhere. Our model may simply replace it there.
- How surveys are triggered and stored.

**Suggested placement (confirm after P0):** features on the watch, model + filter + personal baseline on the phone, only alerts and survey answers to the cloud. Inference costs almost nothing; continuous sensors and the radio are what drain the battery.

## Scripted test sessions (draft for P5)

- **Rest:** 10 min seated, calm. Expect no alert.
- **Exertion while calm:** stairs or a run, then 10 min seated. Expect no alert; this is the main risk.
- **Stress at rest:** 5 min of mental arithmetic under time pressure (count back from 1000 in steps of 13, restart on errors), then 10 min recovery. Expect an alert within a few minutes.
- **Daily wear:** 1–2 weeks, about 6 random surveys a day + a survey after every alert.

## Parked, with reasons

- **Skin conductance (EDA) sensor:** Galaxy Watch8 or later, readable once a second through the Samsung Health Sensor SDK. There is no labelled data with it, so it cannot be trained or tested yet. The shadow log is the way to collect such data later.
- **Other users and new training data:** needs their explicit consent. Health data is a special category under GDPR. Out of scope until the project's future is clear.

## Open questions

- Course deadline and what the instructor expects from the deployment part.
- Which watch Maciej has (model, OS version), and whether the sensor SDK gives raw PPG on it.
