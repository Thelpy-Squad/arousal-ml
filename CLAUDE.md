# University ML project: privacy-first

Maciej trains a model on a dataset for a university project (app with a possible Wear OS watch client).
Sprint task: `50 - Sprints/Sprint 2026-W45/Tasks/Projekt na uczelnię — dane, modele, plan treningu i uruchomienie modelu.md` in the production vault.

## Project context (from Maciej, 2026-11-03; not yet checked against the data)

- **Task:** binary classification of emotional arousal ("pobudzenie") from raw smartwatch sensor data (Samsung Galaxy Watch, probably Watch 3: to confirm). The app takes actions based on the predicted class.
- **App purpose:** supporting psychotherapy. A patient wears the watch, and it flags emotionally important moments (stress or intense positive emotion) for the therapy process.
- **Key requirement: few false positives from physical exertion.** Example: someone climbs stairs, stops moving, and their heart rate is still high. That should not count as arousal. Use motion and activity features from the minutes *before* each window, heart rate in excess of what motion explains, and a per-person baseline. In the app, optionally suppress alerts for a few minutes after activity. Measure the false-positive rate on high-motion and post-motion windows separately. If the data can't separate the two, say so.
- **Labels:** self-reports on the valence–arousal plane (Russell's circumplex). Valence runs negative ↔ positive, arousal low ↔ high. Expected scales: valence −50..50, arousal 0..100 (arousal's neutral point would be 50). Confirm from the dataset docs: there is no universal standard (SAM uses 1–9, others use Likert 1–5/1–7 or −1..1).
- **Classes (decided 2026-11-06, supersedes the original "centre vs extremes" idea):**
  - **Cut out the middle:** drop events with valence AND arousal both in [40, 60] (~5.3k of 17.5k, matching the instructor's slide "cut 40–60, ~5k of 18k"). Also drop arousal == 50 exactly (it belongs to neither class).
  - **Label A (main) = high vs low arousal:** class 1 = arousal > 50, class 0 = arousal < 50. **Positive class for F1 = class 1 (high arousal).**
  - **Imbalance:** after the cut, high arousal is the *majority* (~70/30 estimated), so F1 of class 1 alone flatters the model. Always report balanced accuracy, macro F1 and PR-AUC as well.
  - **Evaluate twice:** (1) on the cut test set (main metric, as the instructor specifies), and (2) on the full test set, with the middle labelled by the 50 line (the realistic metric for the app). Also run a cheap experiment training with and without the cut, compared on the same validation set.
- **Expected bias:** people rate themselves positively, so the centre of the neutral blob sits off-origin, towards high valence and high arousal. Check this with aggregate reports, don't assume it.
- **Data (masked structure scan, 2026-11-03):** source `/run/media/orion/My Passport/LarField` (external drive, 27.8 GB).
  - Layout: `i##/<person hash>/<event id>/` with `<event id>.json` (<1 KB, probably the self-report) and `data.pkl` (~1.6 MB, probably the sensor window).
  - Counts: 7 `i##` folders, **152 people**, each person in exactly one `i##` folder. 17,535 events, a median of ~122 per person (p05 41, p95 168); one person has < 10 events.
  - Gaps: 3 events have no JSON, 2 have no pkl, and 114 pkl files are < 1 KB (probably empty). Drop all of these.
  - The data seems to be already split into one sensor window per event, so the loader can stream: load one pkl, compute features, drop the raw data. The result is one row per event.
  - Person = the hash folder, which is the split group. The meaning of `i##` is unknown.
- **Inside the files** (`reports/event_structure.json`, 50 sampled events):
  - **JSON = one self-report.** The label is `response.arousal` (int) and `response.valence` (int); their scale is still unknown. Also:
    - `response.intenseEmotion` (short str): probably a category, possibly useful for label B
    - `response.comments` (free text: never use, never report)
    - `participant` (ID)
    - timestamps: `emotionTimestamp`, `createdTimestamp`, `startedTimestamp`, `filledTimestamp`
    - `sessionName`, `source`, `status`, `type`, `version`
  - **Leakage, never use as a feature:** `binaryModelOutput` holds an existing model's `highArousalProbability` and `emotionThreshold`. It is present in 42% of events. It's useful only as a reference to compare against, if at all.
  - **pkl = a dict of DataFrames**, about 300 s per event (one 5-minute window), each with a DatetimeIndex:
    - `ACC`, `GYR`, `GRAV`: x, y, z at 50 Hz
    - `HRM`: 4 columns at 12.5 Hz (names masked as `v<1d>`)
    - `HRM_RAW`: `light_intensity` at 25 Hz (raw PPG)
    - `PRESSURE`: 4 columns at 1 Hz
    - `LIGHT`: `light_level` at 1 Hz (sometimes None)
    - `PEDOMETER`: sparse, in 84% of events (steps, walking_steps, running_steps, speed, distance, calories, freq, state). Useful against exertion false positives.
  - **Still unknown:** the HRM/PRESSURE column names.
- **Labels** (`reports/label_report.json`, 2026-11-06, all 17,532 events):
  - **Scales:** both arousal and valence are **0..100 (ints), midpoint 50**. The "valence −50..50" expectation was wrong.
  - **Spike at exactly 50:** 26% of arousal and 24% of valence answers are exactly 50, and the (50, 50) grid cell holds ~3.3k events (~19%). Probably the slider's default left untouched: treat it as a possibly noisy "neutral".
  - **Positive shift confirmed:** arousal mean 57.8 / median 55; valence 58.1 / 56. The two are weakly correlated (Spearman 0.24).
  - **People:** only ~15% of the label variance is between people; most is within a person. Person medians range p05–p95 44–75 for arousal.
  - **`intenseEmotion`:** YES 42%, NO 47%, DONT_KNOW 11%. A ready-made candidate for label B or a sanity check.
  - **`source`:** SCHEDULED 62%, ML_MODEL 28%, SELF_TRIGGERED 10%. ML_MODEL events were triggered by the old arousal model, so they are a biased sample. Never use `source` as a feature, and report metrics on SCHEDULED separately (unbiased).
  - **IDs:** 152 folders but 139 `participant` values. 8% of folders hold more than one participant value, and `participant` is missing in ~2%. **Split groups must merge folder and participant** (connected components), so no person ends up on both sides.
  - **Window timing:** the 5-minute window is **centred on `emotionTimestamp`** (−150 s … +150 s). It usually ends before the survey starts (end − started median −56 s), but the p95 is +150 s, so some windows include the watch interaction while filling in the survey (a motion artifact). The app would therefore detect with a ~150 s delay.
  - Study span ~282 days. `status`, `type` and `version` are constant: drop them.
- **Split:** by person (e.g. `StratifiedGroupKFold` / `GroupShuffleSplit` on person ID). No person appears in two sets. The goal is generalising to new people.
- **Metric:** F1 of class 1, plus the confusion matrix. Fix the label definition before training. Tune the decision threshold on validation, never on test.
- **Open questions:**
  1. ~~A or B?~~ **Decided 2026-11-03: arousal is the main target** (watch physiology tracks arousal well and valence poorly). The 2026-11-06 decision above defines it as high vs low after the cut.
  2. ~~Boundary shape and threshold~~: superseded by the cut plus the 50 line.
  3. ~~Centre~~: 50, the scale midpoint (the instructor's slide splits at 50).
  4. Optional comparison label: `intenseEmotion` YES vs NO (without DONT_KNOW). Not decided; only if time allows.

## The hard rule: you never see a data row

- Never read, print, grep, sample or open anything in `data/` or `notebooks/`, or any data file (`.csv`, `.parquet`, `.xlsx`, `.ipynb`, `.pkl`...).
  This includes indirect ways: a script that prints rows, `df.head()`, `ls` + `cat`, reading notebook outputs.
- Never run code on the real data. Maciej runs it in `notebooks/01_privacy_safe_pipeline.ipynb` in VS Code.
- What you may read: `reports/*.json` (aggregates only), `src/`, `tests/`, this file, `README.md`.
- Column names and the aggregates in `reports/` are fine. Exact values, min/max, rare categories (< K = 10 rows), IDs and free text are not.
- If you need a new statistic, add a function to `src/safe_ml.py` that returns aggregates only (k-suppressed), and ask Maciej to run it and save it with `sm.save_report(...)`.
- If a report ever contains something that looks like a row value (an email, a name, an exact record), stop, tell Maciej, and don't repeat the value.
- Never send anything from `reports/` to the web (WebFetch, WebSearch queries). Generic research questions are fine.
- The guards (`.claude/settings.json` deny rules, `.claude/hooks/block_data_access.py`) are a seatbelt, not permission: don't look for ways around them. Don't edit them unless Maciej asks.

## How to work

- Auto mode is allowed (Maciej's decision, 2026-11-06). Privacy is enforced by the `deny` rules and the hook, not by per-command approval. The hook blocks `data/`, `notebooks/`, data file extensions, the external drive (`/run/media`, `LarField`), and scripts that reference any of them. WebFetch/WebSearch still need approval, and bypass mode stays disabled. Still explain each command in one line before running it.
- Never touch the external drive: real data goes only through Maciej's notebook. Changes to the guards (`.claude/settings.json`, the hook) only when Maciej asks.
- The notebook is off limits to you: put logic in `src/safe_ml.py` (the notebook calls it and reloads it), then tell Maciej which cell to add or re-run.
- **Cells live in `cells/NN_<step>.py`**, one file per step, in percent format (`# %%` = code cell, `# %% [markdown]` = markdown cell). You write and edit them; Maciej copies them into the notebook and runs them there. They never hold results. Never run them yourself: they touch real data.
- The notebook's original template cells (`DATA_PATH`, `data/raw/dataset.csv`) are obsolete: the data is pkl/JSON on the external drive.
- Test code changes on synthetic data only: `uv run pytest -q tests`. The test also checks that no row value leaks into a report; extend it when you add a report.
- Replies: English, short, recommendation first, one question at a time with options A/B.

## Git (Maciej's decision, 2026-11-06)

- **Repo:** private GitHub repo `Orio77/uni-ml-project`, branch `master`. One commit per finished step (e.g. `Step 2: label report`), then push when it goes through cleanly.
- **No `Co-Authored-By` line** and no other AI attribution in commits.
- **Tracked:** `src/`, `tests/`, `reports/*.json`, the notebook *with outputs* (the work record), `CLAUDE.md`, `README.md`, `.claude/`. **Never tracked:** `data/` and data files (see `.gitignore`).
- **Before each commit, Maciej confirms that no notebook cell shows rows.** You can't check this yourself.
- **Never view the notebook's contents through git:** no `git diff`/`git show`/`git log -p` on it. Use `git status` and `git diff --stat` only.

## Method (what to help with)

1. **Preprocessing**, from `reports/profile.json`: which columns to drop (IDs, leakage: anything known only after the label), missing values, scaling, encoding, skew, class imbalance. Raw sensor streams (one row per sample) need windowing into features first: say so if the profile looks like that.
2. **Split**: group split by person/session/device when one entity has many rows; chronological when predicting the future; otherwise stratified random 70/15/15. Test set used once.
3. **Models**: baseline first, then small → large (logistic/ridge, tree, random forest, gradient boosting, small MLP). Compare on validation: metric, fit time, size KB, latency ms.
4. **Deployment**: on the watch only small models (ONNX Runtime Mobile or TFLite, ~< 1 MB); otherwise the phone. Server means user data leaves the device.
