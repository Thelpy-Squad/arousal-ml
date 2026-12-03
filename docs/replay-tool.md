# Replay tool

## What it is

The replay tool runs offline on one recording of field data. It replays the app's naive stress rule, our logistic
models, the filters (activity mute, persistence, cooldown) and per-person tuning, all on the same recording, and
answers eight questions (Q1–Q8). It writes an aggregate report only: counts and shares, suppressed below k = 10.
No row, timestamp, person name or raw value goes into the report.

## How to run

```bash
uv run python -m replay config > replay-config.json     # default settings; edit what you need
uv run python -m replay check --input data/field        # schema check: kinds, row counts, missing columns
uv run python -m replay run --input data/field --model data/models/lite.json --out reports/replay
```

- `run` options: `--model PATH` (one or more model JSON files), `--config PATH` (a partial file is fine; missing
  keys keep their defaults), `--out DIR` (default `reports/replay`, relative to the current folder).
- `run` writes `replay_report.json` and `replay_report.md` into `--out` and prints four status lines (persons,
  variants, the two paths).
- `check` prints the schema per kind and the missing raw files. `check --battery` also reads every raw file (slow):
  the rows of unknown raw streams and the watch battery rows. Per kind it prints the extra column names that are
  shown and `extra_unprintable`, the count of header cells that are not shown (see Errors).
- Exit code 0 on success, 2 when an input or setting cannot be used. The message names a file kind, a column or a
  count, never a cell value (see Errors).
- Claude cannot run the tool on real data: Maciej runs it. The tests use synthetic recordings only.

## Input folder

Current layout: one folder per person, holding one zip per export from the phone (`docs/test-export-format.md`):

```
data/field/                                  the --input folder
  person-A/                                  one folder per person (any name; never shown in the report)
    thelpy-arousal-<UTC stamp>.zip           one export: manifest, windows, samples, moments, surveys, raw watch files
    thelpy-arousal-<UTC stamp>.zip           a later export; consecutive exports overlap
    sessions.csv                             optional: our session log
  person-B/
    ...
```

- `--input` can also be one person folder on its own.
- Zips are read in file-name order, which is export order (the stamp is UTC). Each table is merged over the exports
  by its key (see the zip table); a later export's row replaces an earlier one with the same key.
- A zip member that lacks a required column is left out (status `missing_columns` in `check`); the run goes on with
  the others. At least `sensor_windows` or `ibi` is needed.
- Zip exports and loose files may not be mixed in one person folder (exit code 2). The loose layout below is the
  legacy input; the tool still reads it.

## Zip export

| Member | Used as | Merge across exports |
|---|---|---|
| `manifest.csv` | `app_version`, `raw_retention_days`, `branch_flag` of the latest export (no timestamps are kept) | the latest |
| `sensor_windows.csv` | the 60 s windows (`windows`) | key `window_start`, later wins |
| `ibi.csv`, `eda.csv`, `motion.csv` | raw samples | a later export replaces the earlier rows from its own first timestamp |
| `moments.csv` | the app's moments: `id`, `started_at`, `source` (`WATCH` = the app's detector, `MANUAL` = a mark), `status`, `detector_version` | key `id`, later wins |
| `survey_responses.csv` | surveys (below) | key `id`, later wins |
| `phone_battery.csv` | phone battery samples (`device = phone`) | key `ts` |
| `raw_files.csv`, `raw/<window_start_ms>_<file_id>.csv.gz` | watch raw data: one gzip CSV per watch minute (below) | key `file_id`; read from the newest export that holds the file, only when a step needs it |

Only the columns above are read; free text (moment descriptions, notes) is not exported and never loaded.

**Surveys.** Triggers `RANDOM`, `ALERT`, `MANUAL` (the older names `SCHEDULED`, `WATCH`, `SELF_TRIGGERED` are mapped;
anything else is `OTHER`, counted, not used). `ref_at` is the moment an answer refers to: `scheduled_at` for `ALERT`
and `MANUAL` (the moment's start), `prompted_at` for `RANDOM` (the planned time when there is no prompt). Every
consumer of a survey time uses `ref_at`: the alert hit window and the personal tuning. A row without `ref_at` is
dropped and counted (`survey_no_time`). An answer is present when `answered_at` and `arousal` are. A silently saved
`ALERT` or a `MANUAL` mark has no `prompted_at`.

**Raw watch files.** Gzip CSV with `stream,ts,v0..v15`; `ts` is epoch ms. The value columns per stream are the table
in `replay/rawstore.py` (`STREAMS`): `acc`, `gyr`, `grav`, `acc_s` (x, y, z), `prs`, `lux`, `stp`, `hra`, `ppgr`,
`hr`, `ibi`, `eda`, `ppg`, `bat` (level, charging). Values are float64. Unknown streams are counted (`raw_stream_other`)
and skipped. A raw file that is listed but in no export is counted (`raw_files_missing`); a file that is not a gzip
CSV stops the run without its content. `RawStore.load` reads only the files whose minute overlaps the requested
range (plus a margin); `scan("bat")` reads all files once and keeps only the battery rows, which become watch rows of
the battery (charging = level 1). Some samples arrive late and fall before their file's minute.

Loading a person reads no raw member: the missing raw files are found from the zip listings alone. The watch battery
is read when it is needed: `Recording.battery()` (Q8, `check --battery`). A corrupt raw file therefore stops the run
where the raw data is first read, with the same message.

The raw files also mark steps as worn: a step is worn when a raw minute started in the 90 s before it. A recording
with raw files only (no beats, no motion, no EDA) still has a decision grid, from the raw minutes. The `worn` flag only
means the recorder wrote a raw minute (true on the charger too), not that the watch is on the body: that is `on_wrist`
(`replay/onwrist.py`).

## Motion

A step's `motion` is the app window's motion where the window exists (`motion_source` = `window`). Without a window
(a recording with raw files only, or a step the windows do not cover) it is the app's motion from the raw
accelerometer (`motion_source` = `raw`): over the 60 s before the step, the nearest-rank percentile
(`windows.motion_percentile`, 0.9) of the per-second population variance of |a|, as the app's motion reducer takes it
over a window. Each step uses the stream `acc_s` where its own 60 s window holds an `acc_s` sample, else `acc` (a day
with `acc_s` in only some minutes gives the other minutes their `acc` motion). Raw minutes are read one Warsaw day at a
time, and only for the steps without window motion. `high_motion`, `post_motion` and the activity mute use this
motion. `stream.attrs["motion_steps"]` counts the worn steps with a motion value (pooled as
`exposure.steps_with_motion`); with fewer than k = 10 of them, Q2 carries a `motion_note` warning (Markdown:
"Warning: …"): the high-motion and post-motion split is empty and the activity mute never fires.

## Legacy layout: loose files

One file per kind and export, `thelpy-sensor-<kind>-<stamp>.csv`. `<stamp>` is any text; it only orders the exports.
Several exports of one kind overlap: they are read in file-name order, and each later file replaces the earlier
rows from its own first timestamp onwards. A kind whose file lacks a required column is left out (status
`missing_columns`). A headerless file (its first row is data) is left out the same way, and none of its cells is
shown. At least one of `ibi` or `windows` is needed.

Today's export (the app's debug CSV, `core/sensing/README.md`):

| Kind | Columns | Notes |
|---|---|---|
| `windows` | `window_start,rmssd,mean_hr,eda_level,motion,valid` | 60 s windows as the app computed them; empty cell = null |
| `ibi` | `ts,ibi_ms,status` | beat intervals; status 0 = ok |
| `eda` | `ts,value` | skin conductance |
| `motion` | `ts,variance` | per-second variance of acceleration magnitude |

Extended kinds, **PENDING**: the column table lives in `replay/schema.py` (marked `# PENDING`). Optional columns are
in brackets.

| Kind | Columns | Aliases |
|---|---|---|
| `hr` | `ts,bpm` [`status`] | `hr` → `bpm` |
| `acc`, `gyro` | `ts,x,y,z` | |
| `ppg` | `ts,value` [`status`] | `green` → `value` |
| `pressure` | `ts,value` | `hpa` → `value` |
| `light` | `ts,value` | `lux` → `value` |
| `steps` | `ts,steps` | `count` → `steps` |
| `battery` | `ts,device,level` [`charging`] | `pct`, `level_pct` → `level`; device `watch` or `phone` |
| `survey` | `prompted_at,trigger,arousal,valence` [`answered_at`] | `ts` → `prompted_at`, `source` → `trigger` |

- Survey triggers are upper-cased and mapped: `WATCH` → `ALERT`, `SCHEDULED` → `RANDOM`, `SELF_TRIGGERED` → `MANUAL`;
  anything else → `OTHER` (counted, not used). `arousal` and `valence` run 0–100; an empty cell is an unanswered
  survey. A missing `answered_at` equals `prompted_at` when arousal is given. The legacy survey's reference time
  `ref_at` is its `prompted_at`.
- Columns the tool does not use (free text, comments) are never loaded.

## Session log (`sessions.csv`)

Our own log of scripted sessions in the person folder. Columns `start,end,type`; extra columns are ignored.

- `start` and `end`: ISO-8601 with `Z` or an offset, converted to UTC.
- `type`: `rest`, `exercise`, `stress` or `other` (anything else → `other`). Lower-case is fine.
- Rows with `end` at or before `start` are dropped and counted.

```csv
start,end,type,note
2026-12-01T09:30:00+01:00,2026-12-01T09:45:00+01:00,rest,
2026-12-01T10:30:00+01:00,2026-12-01T10:38:00+01:00,stress,
2026-12-01T11:00:00Z,2026-12-01T11:15:00Z,exercise,
```

## Rule baseline

The app's rule (`replay/app_rule.py`) runs on the baseline schedule of the app's `BaselineWorker`:

- Nothing is computed during the learning period: from the Warsaw day of the first window, for `rule.learning_days`
  days (default 7, the app's `DEFAULT_LEARNING_PERIOD_DAYS`). Set it to 0 when the test build used the debug baseline
  shortcut (`BaselineShortcut`), which has no learning period. No rule alert comes before the period ends.
- The first baseline, at the first refresh after the period, is computed from the windows of the learning period only
  (from its first Warsaw midnight to its last). When those have too few valid windows, the rolling history is used.
- Later refreshes use the rolling history: the windows that start within the last `rule.rolling_days` (default 14) and
  end by the refresh instant.
- A refresh with too little data keeps the baseline in use before it, as the app does. A low-wear day therefore does
  not switch the rule off.
- Refresh instants are Warsaw midnight and every `rule.refresh_hours` after it (default 24). A baseline serves the
  steps up to the next instant.

## Model JSON

Two formats. Both score `logit = intercept + sum(coef * (x - mean) / scale)`, `score = sigmoid(logit)`, and alert
when `score >= threshold`. `name` is the model's name in the variant list; `lookback_s` is optional (the config's
`lookback_s` applies when absent). Unknown feature names are an error, and the message lists the known ones.

**v1, `thelpy-arousal-logreg`** (the export of `safe_ml.app_model_spec`, `docs/model-feature-spec.md` section 6).
Keys: `format`, `format_version` (1), `model` (alias `name`), `input_features` (alias `features`), `feature_order`
(optional; must be the inputs followed by the `<h>_excess` names), `impute_median` (a missing feature takes it),
`scaler_mean` and `scaler_scale` (or `scaler: {mean, scale}`), `coef`, `intercept`, `threshold`, `lookback_s`
(optional), `hr_excess` (`hr_cols`, `motion_cols`, `motion_impute`, `regressions: {h: {intercept, coef}}`, or null),
`person_baseline` (`columns`, `min_prior` (default 5), `suffix` (must be `_pdev` when present), or null), `version`
(optional label of the training run) and `input_units` (optional: feature prefix → unit text). Ignored: `created`,
`sklearn_version`, `scoring`, `training`, `cv`, `feature_spec`, `person_baseline.method`. The keys are the ones
`safe_ml.app_model_spec` writes; `replay/model_spec.py` (`_from_v1`) is the one place to rename them.

**Parity with the reference scorer** (`tests/test_replay_spec_parity.py`). Models are fitted with the training code
(`safe_ml._make_pipe`, `safe_ml.app_model_spec`) on synthetic rows for the three feature lists of the spec's appendix A
(app_field 39 + 25 `_pdev`, app_full 46 + 30, app_lite 20 + 20, each with its HR-excess step), written as JSON and read
back. The replay's probabilities equal `safe_ml.score_from_spec` and the pipeline's `predict_proba` within 1e-9
(measured: below 1e-15) on rows with missing values (motion and heart-rate inputs included), and every decision at the
threshold is the same. The test model is L2 so that no weight is zero and every term (HR excess included) is compared.

**Unit notes** (`model_spec.unit_notes`, listed under Pending inputs of the report): from the model's `input_units` and
the raw settings. A model with gyroscope features in deg/s and `raw.gyro_scale` not 57.2958, a model with `pressure_v1`
in hPa and `raw.pressure_column` not `v1`, any model with `ppg_` features and a `raw.ppg_source` other than the decided
`ppg` or `ppgr:v5`, and any model with `hrm_` features (no Watch 8 equivalent) each get one line.

```json
{"format": "thelpy-arousal-logreg", "format_version": 1, "model": "app_full", "input_features": ["motion_linmag_mean_pre", "cov_ACC_pre"],
 "impute_median": [0.5, 1.0], "scaler_mean": [0.5, 1.0], "scaler_scale": [0.3, 0.1], "coef": [0.8, 0.0],
 "intercept": -0.5, "threshold": 0.5, "hr_excess": null, "person_baseline": null}
```

**v0, `replay-logreg-v0`** (the interim test format): `name`, `features` (`hr_mean`, `rmssd`, `motion_p90`, the app-lite
examples), `scaler`, `coef`, `intercept`, `threshold`, optional `lookback_s`. No imputation: a NaN feature keeps the
score NaN.

**Feature names.** The registry (`replay/features.py`) has the app-lite features (`sensor_features.APP_LITE_FEATURES`,
from the watch's beats and motion, always the 150 s before t) and the three examples. The app-full families
(`motion_`, `hrm_`, `ppg_`, `pressure_`, `light_`, `ped_`, `cov_`, `gapmax_`) come from the raw adapter (below). The
adapter ignores `lookback_s` and always uses the 150 s before t, as the training features do.

**Person baselines** (`<c>_pdev`, `person_baseline.columns`): `c_pdev = c(t) - median(earlier values of c)`, causal,
NaN with fewer than `min_prior` earlier values. Config `model.pdev_mode`:

| Mode | Earlier values | Refresh |
|---|---|---|
| `survey_moments` (default) | the values at the person's survey moments, each one known to the app from its known time (below). A moment's value is the feature at its own `ref_at`, the window ending exactly there as in training, computed on the moment times themselves: `raw.every_steps` does not apply to these values. The training windows were the survey moments, so the app can keep this baseline | at each moment |
| `steps` | every earlier on-wrist grid step (`model.pdev_record`) | every `model.pdev_refresh_min` (default 60) minutes |

In `steps` mode, `model.pdev_record` picks the steps that feed the medians: `on_wrist` (default) takes only the steps the
watch was on the wrist (`onwrist.py`: a valid SDK heart rate in the 60 s before the step and not charging); `all` takes
every step (the old rule, kept for comparison). Off-wrist steps still get a deviation against those medians. Without raw watch files `on_wrist` is refused with a config
error: use `all` for such a recording.

Survey moments in `survey_moments` mode, by trigger (the known time is when the app holds the moment; a step `t` uses the
moments known strictly before `t`):

| Trigger | Value time | Known time |
|---|---|---|
| `RANDOM`, `MANUAL` | `ref_at` | `ref_at` |
| `ALERT` | `ref_at` (the episode start) | `prompted_at` when the row has one, else `ref_at` + 90 s + 300 s (the decision delay with the default 2 windows, then one watch send interval; `filters.alert_known_delay_ns`) |
| `OTHER` | not used | not used |

Which ALERT moments exist depends on the app's live rule, not on the replayed variant. The baseline of a step is the median
of the moments known before it, so the steps up to the known time of an alert do not see that alert.

A step where the watch is not worn gets NaN, even when imputation could fill its features.

## Raw adapter (app-full features)

`replay/raw_features.py`. For each grid step t, the samples in `[t - 150 s, t)` (exactly the training window) of the raw
streams are mapped onto the training sensor tables, and `sensor_features.window_features(..., causal=True)`
computes the features. The training code is the definition; the adapter only maps streams and slices. The
training pkl's naive UTC index is used, so `t` is passed as a naive UTC time too.

| Training sensor | Raw stream (`STREAMS`) | Mapping |
|---|---|---|
| `ACC` | `acc` (x, y, z; Android, 50 Hz) | as is |
| `ACC` (for app-lite only) | `acc_s` if the window holds it, else `acc` | as is |
| `GYR` | `gyr` (x, y, z; rad/s) | times `raw.gyro_scale` |
| `GRAV` | `grav` (x, y, z) | as is |
| `HRM` | `hra` (`hrm_source: hra`): bpm, accuracy; or `hr` (`hrm_source: hr`): bpm, status | `hra`: bpm 0 where accuracy <= 0; `hr`: bpm 0 where bpm <= 0; status not used. bpm goes to `hrm_column` (default `v1`), the other three of `hrm_columns` are NaN |
| `HRM_RAW` | `ppg` (`ppg_source: ppg`): green; or `ppgr` (`ppg_source: ppgr:v<k>`): channel v<k> | the value becomes `light_intensity`; status not used |
| `PRESSURE` | `prs` (hpa) | goes to `pressure_column` (default `v1`) of `pressure_columns`; the others NaN |
| `LIGHT` | `lux` (on change) | one value per clock second: the last sample of the second, labelled with the second's end (a value is known once its second is over), forward-filled for at most `light_ffill_s` (300) seconds; seconds still empty are dropped, so `cov_LIGHT_pre` counts the seconds with a value |
| `PEDOMETER` | `stp` (cumulative steps) | `steps` only; the other seven pedometer columns NaN |

**Coverage rescale** (`raw.cov_rescale`, `raw.field_rates`): `cov_<S>_pre` is multiplied by `nominal rate / field rate`
for each sensor in `field_rates` (default `{"HRM": 1.0}`: the watch's HR is 1 Hz, the training HRM 12.5 Hz), so
coverage keeps meaning the share of expected samples. `gapmax_*` is not rescaled: a gap in seconds is a gap.

**Units.** Acceleration in m/s² (gravity included, as in the training data); heart rate in bpm; light in lux (log1p
in the features); steps cumulative.

**Cost and reads.** Raw data is read one Warsaw day at a time, with a lead-in of `max(300 s, light_ffill_s + 150 s)`,
through `RawStore.load` (only the files of that range are read). A step costs about 40 ms with every app-full feature
(measured on a synthetic hour: 100 steps in about 4 s, including the raw read). `raw.every_steps = k` computes every
k-th step; the steps in between hold the last computed values, which is causal (they use earlier data only).
A Warsaw day of raw data is held in memory at once: a dense day is the largest memory use of the tool.
Whole run, measured on the end-to-end test (`test_replay_e2e.py`: two persons, 8 h of dense raw minutes with all
streams, the app_field model with its 39 base features, `every_steps = 2`, the PPG scan and the app-lite check): about
70 s, so roughly 9 s per recorded hour, or 3–4 min per fully worn day; double it with `every_steps = 1`. Each consumer
(the motion of the grid, the model features, the app-lite check, the PPG scan, the battery) reads the raw files of a
day on its own, so a raw minute is decompressed several times; there is no cache across consumers.

**Missing data.** A stream with no rows in a window gives NaN for its features and 0 for its coverage; a recording
without raw files gives NaN for every app-full feature (imputed by the model, as usual). Unknown app-full names raise
`ValueError` when the features are computed.

**Decisions where the docs are silent** (all in `RawCfg`, so they can be changed):
- The light value of a second is labelled with the second's end (a value is used only after its second is over). The
  lead-in grows to cover the 300 s fill, so the first steps of a day see the same light values as later ones.
- The window is exactly 150 s (`sensor_features.PRE_S`), as in training: the one-pass filters start at -150 s, as they
  did when the training windows were built, so a pre feature equals the training value for the same samples.
- A raw minute counts as worn for the steps 0–90 s after its start (`window_start` in `[t - 90 s, t)`).
- The adapter does not use the model's `lookback_s`.

**Decided** (`docs/model-feature-spec.md` appendix A.1, from the training aggregates in `reports/step7_units.json`):
- **Gyroscope units.** The training GYR is in deg/s (per-window median |gyr| p50 5.5, p75 26) and Android gives rad/s:
  `gyro_scale = 57.2958` (default).
- **Pressure column.** Training `v1` is hPa (p50 1000.2; `APP_FIELD_PRESSURE_COL = "v1"`): `pressure_column = "v1"`.
- **PPG channel.** Decided 2026-11-26 from an on-wrist check (20 minutes against the watch's own heart rate, one-minute
  segments): the SDK green stream `ppg` (`PPG_CONTINUOUS`, 25 Hz) matched in 9 of 11 segments (median |diff| 2.0 bpm),
  the vendor channel `ppgr:v5` in 9 of 12 (median 2.2 bpm), and `ppgr:v1` in 4 of 12 (median 20 bpm: not the pulse).
  Default `ppg_source = "ppg"`. `ppgr:v5` is the equivalent fallback when developer mode is off (the SDK stream needs
  Health Sensor developer mode, the vendor stream does not). Only beat timing is used, so the amplitude scale does not
  matter.

**PENDING (not decided; defaults are the best guess):**
- **HRM.** The field has one bpm stream at 1 Hz; the training HRM has four masked columns at 12.5 Hz. The `hrm_*`
  features therefore have no real equivalent. `app_field` leaves them out (`APP_FIELD_EXCLUDE`: `hrm_`, `cov_HRM_pre`,
  `gapmax_HRM_pre_s`), and a model that uses them is scored on the bpm in `hrm_column` only.
- **Pedometer.** Only the step counter; `ped_steps_gain_pre` is the one pedometer feature the field watch can give.

**Model names and default variants.** `default_variants` builds five variants per model name: `M`, `M+mute`,
`M+mute+persist`, `M+mute+persist+cooldown`, `M+mute+persist+cooldown+personal`. The names `app_lite`, `app_full` and
`app_field` are the usual model names (the app-lite, the full and the field model); the replay treats them alike and
only the features in each file differ.

## Config

`python -m replay config` prints every setting. The main ones and their defaults:

| Setting | Default | Meaning |
|---|---|---|
| `lookback_s` | 150 | seconds before each decision time that features may use |
| `windows.source` | `auto` | `export` rows where present, else `recompute` from raw; or `export` / `recompute` only |
| `windows.min_accepted_ratio` | 0.5 | share of accepted beats for a usable pulse (Q7) |
| `windows.motion_threshold` | 10.0 | motion variance above which a window is invalid |
| `rule.refresh_hours` | 24.0 | baseline refresh every N hours, starting at Warsaw midnight |
| `rule.rolling_days` | 14.0 | history the baseline uses (windows that start within it and end by the refresh) |
| `rule.learning_days` | 7.0 | learning period in days from the first window's day; no baseline before it ends. 0 for the debug baseline shortcut build (see Rule baseline) |
| `rule.k`, `rule.m` | 1.5, 1.5 | the app's rule thresholds |
| `rule.min_consecutive_windows` | 2 | qualifying windows in a row before an alert |
| `mute.minutes` | 10.0 | no alert for this long after high motion |
| `mute.motion_threshold` | 10.0 | motion that counts as high |
| `persistence.k`, `persistence.m` | 3, 4 | fire only when k of the last m steps fired |
| `cooldown.minutes` | 30.0 | minimum gap between kept alerts |
| `cooldown.daily_limit` | null | at most this many alerts per Warsaw day |
| `cooldown.quiet_start`, `quiet_end` | null | no alerts in this Warsaw clock span (set both or neither) |
| `personal.n_surveys` | 20 | labelled surveys used to tune a person (in answer order) |
| `personal.fit_offset`, `fit_threshold` | true, false | tune the logit offset (recommended), the threshold, or both. Step 7 found that a per-person threshold hurts at almost every N, so it is off by default |
| `personal.offset_l2` | 1.0 | penalty on the offset |
| `personal.triggers` | RANDOM, ALERT, MANUAL | survey triggers used for tuning |
| `scoring.hit_before_min`, `hit_after_min` | 10.0, 3.0 | a survey is flagged by an alert from 10 min before its reference time (`ref_at`) to 3 min after it: an ALERT's reference is the episode start, and a causal detector fires 1.5–3 min later. Alerts are timed by sample time; if a model runs on the phone, the watch's 5-min batches can delay a live alert by up to 5 min, so widen `hit_after_min` to judge that latency |
| `scoring.live_match_min` | 3.0 | Q1 live check: a WATCH moment and a kept replayed alert match when their decision times lie within this many minutes (decision time = episode start + 90 s with the default `min_consecutive_windows`) |
| `model.pdev_mode` | `survey_moments` | person baseline of the `_pdev` features: `survey_moments` or `steps` (see Model JSON) |
| `model.pdev_refresh_min` | 60.0 | `steps` mode: how often the person median is refreshed |
| `model.pdev_record` | `on_wrist` | `steps` mode: which steps feed the person medians, `on_wrist` (only on-wrist steps) or `all` (every step, the old rule) |
| `raw.gyro_scale` | 57.2958 | multiplies the gyroscope: Android rad/s to the training deg/s |
| `raw.ppg_source` | `ppg` | `ppg` (SDK green, decided 2026-11-26), `ppgr:v5` (the fallback when developer mode is off) or `ppgr:v<k>` (any other vendor hr_raw channel k) |
| `raw.hrm_source` | `hra` | `hra` (Android bpm, accuracy <= 0 is 0) or `hr` (SDK bpm, bpm <= 0 is 0) |
| `raw.hrm_columns`, `raw.hrm_column` | v1..v4, v1 | the four HRM columns of the training table and the one that holds bpm |
| `raw.pressure_columns`, `raw.pressure_column` | v1..v4, v1 | the same for hPa (training `v1` is hPa) |
| `raw.light_ffill_s` | 300.0 | light is held for at most this many seconds after its last sample |
| `raw.cov_rescale`, `raw.field_rates` | true, `{"HRM": 1.0}` | coverage of field sensors against their training rates (see the raw adapter) |
| `raw.every_steps` | 1 | compute every k-th step of the app-full features; the steps between hold the last values |
| `scoring.high_motion_threshold` | 10.0 | motion that marks a high-motion step |
| `scoring.post_motion_min` | 10.0 | minutes after high motion that count as post-motion |
| `scoring.session_post_min` | 10.0 | minutes after a scripted session that count for its matching |
| `scoring.night_start`, `night_end` | 22:00, 07:00 | night hours (Warsaw time; the span may cross midnight) |
| `variants` | null | null = the default list (below); or a list of your own variants |

Setting names are dotted paths. A config key that does not exist is an error (exit code 2).

## Variants

Each variant is one detector stack. Without `variants` in the config, the default list is:

| Variant | What it is |
|---|---|
| `rule` | the app's rule as it is |
| `rule+cooldown` | the rule with the cooldown |
| `rule+mute+persist+cooldown` | the rule with mute, persistence and cooldown |
| `M` | model M alone (threshold from its JSON) |
| `M+mute` | M, no alert for 10 min after high motion |
| `M+mute+persist` | M, mute, and persistence (by default 3 of the last 4 steps) |
| `M+mute+persist+cooldown` | the same, with the cooldown |
| `M+mute+persist+cooldown+personal` | the same, with a per-person logit offset (and the threshold only when `personal.fit_threshold` is on) tuned on the first labelled surveys; causal (steps up to the tuning point are unchanged; the point lies after every hit window the fit read) |

`M` is the name in each model JSON. Without a model only the three rule variants run.

## Questions

The numbering differs from the plan's table (`docs/2026-11-24-plan-model-to-watch-test.md`): the replay's Q1–Q4 are
the plan's Q1–Q4, Q5 (filters) is the plan's Q6, Q6 (per-person tuning) is the plan's Q7, Q7 (usable pulse) is new,
and Q8 (battery) is the plan's Q5.

| Question | Measures (per variant where marked) |
|---|---|
| Q1 Does the replay compute the same thing as the app? | windows recomputed from raw vs exported: compared, RMSSD and mean HR matches, validity matches, export-only and recompute-only counts. Live rule (zip exports with moments): WATCH moments against the replayed `rule` alerts after the app's cooldown (see Q1 live check below): moments, matched, alerts with no moment. App-lite source (below). PPG channel scan (below): which hr_raw channel matches the watch's heart rate. Golden vectors: see Tests. Model scorer against `safe_ml.score_from_spec`: tests (Model JSON). Model parity on the device: PENDING |
| Q2 Does exercise while calm cause alerts? | alerts and steps by category: high motion, post motion, rest (per variant, and per hour); scripted exercise sessions with an alert, alerts during and in the 10 min after |
| Q3 Does it fire under real stress at rest? | scripted stress sessions detected (alert inside the session or in the 10 min after), share and median delay; RANDOM survey recall |
| Q4 How often does it bother a calm person? | alerts at rest per hour and per day (per variant) |
| Q5 Do the filters help? | RANDOM surveys: misses, false alarms, precision, balanced accuracy; ALERT surveys flagged and their precision; MANUAL recall (per variant) |
| Q6 Does per-person tuning help? | general against personalised variant, on the surveys whose hit window starts after each person's tuning point plus a margin (`ref_at` minus `hit_before_min` is later than the point + `cooldown.minutes` + `persistence.m` x 30 s, so an untuned alert before the fit cannot still hold the cooldown or the persistence): RANDOM miss rate, false-alarm rate, balanced accuracy; persons tuned and persons with too few surveys. The tuning point is the later of the last tuning answer and the end of the last hit window the fit read (`ref_at` + `hit_after_min`). The margin is the same for both variants of a pair |
| Q7 How often is the pulse usable? | share of worn whole minutes with a usable pulse (accepted beats ≥ `min_accepted_ratio`) and a valid window, day against night |
| Q8 What does it cost in battery? | drain in %/h per device (watch, phone), day against night, from discharge pieces (no charging, gaps ≤ 30 min). Reads the watch's raw battery samples here |

**Q1 app-lite source check** (`replay/lite_check.py`; model-feature-spec section 3.2, the known gap). Runs whenever raw
files exist. On every whole 5-minute step (UTC) whose raw window holds accelerometer and PPG samples, the training
definition of the app-lite beats (`sensor_features.app_lite_features` on the raw samples) is set next to the watch's
own (the registry's `lite_hr_mean_pre` and `lite_rmssd_pre`, from the watch's IBIs). Per feature the report gives the
steps with both values, the steps with exactly one value (`one missing`: the watch had no valid beat or the PPG had
none), and the median absolute difference of the pairs with both. The differences stay in memory; the report shows the
median only (k-suppressed). The check uses `acc_s` where the window holds it, else `acc`.

**Q1 PPG channel scan** (`replay/ppg_scan.py`). Runs whenever raw files exist. On every whole 5-minute step (UTC) whose
150 s window holds ppgr samples, each of the 16 vendor channels (`ppgr:v0` to `ppgr:v15`) goes through the training beat
detector (`sensor_features.ppg_features`, causal), and its heart rate is set next to the watch's own (the `raw.hrm_source` stream:
`hra` readings with accuracy above 0, or SDK `hr` readings above 0). Per channel the report gives the steps, the steps with both heart rates, the steps whose two heart
rates lie within 5 bpm (`hr match`, a part of the steps with both) and the median absolute difference (k-suppressed).
The pulse channel is the one that matches the watch on most steps, with the smallest median difference. A beat count
alone does not identify it: the detector also finds beats on noise and on a constant channel. The report names the
configured `raw.ppg_source`, which defaults to `ppg` (decided 2026-11-26 from the on-wrist check; see Decided above).

**Q1 live check** (zip exports with moments). The plain `rule` alerts are replayed, and the app's cooldown is applied
first, as `DetectionOrchestrator.handle` does (`replay/filters.py`, `app_cooldown_keep`). An episode starts at its alert
time minus `(min_consecutive_windows − 1) × 30 s + 60 s`. It is skipped when a moment already stored lies in the open
interval (start − 30 min, start + 30 min) (`MomentDao.countBetween`: `from <= started_at < to`, from = start − 30 min
+ 1 ms). Each kept episode is stored in turn, so only earlier kept episodes can block an episode, as in the app. A
MANUAL mark blocks only if it is already stored when the app handles the episode: marks up to the alert time plus one
watch send interval (5 min) count, later ones do not. The real handling time can differ by a few minutes (backlogs).

## Privacy

- Suppression with k = 10 (`replay/privacy.py`): a count of 1–9 shows as `suppressed` (`<10` in the Markdown). A
  share needs a denominator of at least 10, and neither its count nor the complement (denominator minus count) may be
  1–9 (`privacy.rate_k`). Events per hour need at least 10 steps of exposure and no count of 1–9.
- Complementary suppression (`replay/report.py`, `_Table`): the cells that sum to a shown total are protected together.
  The groups are: a survey set's positives (tp + fn) and total; a trigger row (total = labelled + exact 50 + unanswered,
  labelled = high + low); the windows (compared = matched + mismatched, per feature); the live moments; the usable and
  valid minutes; the stress sessions (detected + missed); and a personalised variant's tuned and too-few persons (against
  the person count in the meta). When a part is suppressed while its total is shown, the smallest other shown part is
  suppressed too, or the total when no part is left. A computed cell that is not printed (missed sessions, the
  complement of a count) counts as unknown to the reader. A rate with a suppressed part is suppressed. Two checks run on
  every group: no suppressed value equals a shown total minus the shown parts, and none equals the count a shown rate
  implies (rate × denominator).
  Balanced accuracy needs 10 positives and 10 negatives. A median needs 10 values. Hours show to 0.1 only when the
  steps or samples behind them reach 10.
- Never in the report: person folder names, timestamps, row values, survey arousal or valence values, free text,
  comments and notes, input file paths. The report holds no per-row lists: the tests check that no list in it is
  longer than 20 items.
- The report does hold: counts, shares, column names of schema issues, file counts, the config values, the model
  and variant names.
- Tests check that a recording with sentinel values produces no timestamps, no sentinel value and no person folder
  name in the report, in the stdout or in the stderr.

## Errors

- An input or a setting that cannot be used stops the run with exit code 2 and one `error:` line on stderr. No traceback
  is printed.
- Two kinds of message are shown, and neither holds a cell value. An input error (`ReplayInputError`) names a kind, a
  column and a count, e.g. `ibi: column ts has 1 unreadable non-empty cell(s)`. A setting or model error
  (`ReplayConfigError`) names the setting, the key or the feature, e.g. an unknown config key.
- Any other failure prints only its exception type and `details withheld`. pandas can quote a cell value in its
  message, so those details are never shown.
- A timestamp or epoch value outside the range pandas holds (about 1677 to 2262) is an unreadable cell, counted like
  any other.
- A header cell that is a number, a timestamp or not a plain identifier is never shown. `check` counts it as
  `extra_unprintable`. A headerless file is left out as `missing_columns` with no cell shown.
- Surveys and moments without an id: each such row is identified by its other columns (survey: trigger, scheduled and
  prompted time; moment: source and start), and a row exported twice counts once. `counts["empty_id_rows"]` counts the
  rows read.

## Pending inputs

- **Extended kinds in the legacy layout.** `replay/schema.py` still assumes the extended kinds above for loose files.
  The zip export (`docs/test-export-format.md`) is the current input; the watch's own streams come from its raw files.
- **Sensor probe.** `docs/2026-11-25-sensor-probe.md` is in the docs; the rated units follow it. The report's "probe
  missing" line appears only while that file is absent. The probe's open items (developer mode, on-wrist PPG) remain.
- **Model features.** `docs/model-feature-spec.md` (draft) is the reference for the app-lite and app-full features.
  The app-full features now come from the raw adapter; the open decisions are listed under the raw adapter.
- **Model parity on the device (Q1).** Needs the app's logged probability per window in the export.
- **Model file key names.** Settled: the keys `safe_ml.app_model_spec` writes (Model JSON); the parity test reads files
  that function wrote.

## Tests

```bash
uv run pytest -q tests/test_replay_*.py
```

- `test_replay_loader.py`: file reading, column checks and aliases, overlapping exports, session log, errors that
  name no values.
- `test_replay_parity.py`: `app_rule` against the app's Kotlin tests (ported) and golden vectors. The golden vectors
  are read from the sibling app checkout `thelpy_mobile_and_wearOS` (or `THELPY_APP_REPO`); the test skips when it
  is missing.
- `test_replay_detectors.py`: the 30 s grid, the rule against `app_rule.detect` (same events), the baseline schedule,
  mute, persistence, cooldown, personal tuning (causal), model JSON checks, variant names.
- `test_replay_scoring.py`: the counts behind Q1–Q8 (one test per question, suppression at k, no timestamps or names
  in the report, missing inputs marked as not available).
- `test_replay_cli.py`: `run`, `check` and `config` end to end on synthetic recordings, the no-row-leak checks, a
  static guard against row-printing calls, and exit codes.
- `test_replay_zip.py`: two overlapping zip exports of one person (no duplicate windows, surveys, moments or overlap
  beats), `ref_at` per trigger, rows without a time, the battery (phone and watch), the manifest, raw range reads and
  dtypes, unknown and missing raw files, corrupt raw files, mixed layouts, `check` and `run` on a zip folder, the Q1
  live check, and the no-row-leak check on a zip run.
- `test_replay_model.py`: model files (v0, v1, aliases, load errors), app-lite parity with the training code, causality,
  person baselines in both modes, the logistic detector, variants.
- `test_replay_raw.py`: the raw adapter against `window_features` on hand-built windows (exact, NaN positions included),
  the stream mappings (gyro scale, HRM zero rules, configured columns, light resampling, pedometer gain, coverage
  rescale), causality, `every_steps`, the worn and grid rules for raw minutes, the raw motion of a step (the 90th
  percentile, `acc_s` before `acc`), an app-full v1 model end to end, the lazy
  battery (no raw read at load), `check --battery`, and the Q1 app-lite check with its no-row-leak test. The cost per
  step is the duration of `test_one_hour_of_steps_cost_is_reported` over its 100 steps.
- `test_replay_spec_parity.py`: model files written by `safe_ml.app_model_spec` (fitted on synthetic rows for the
  app_field, app_full and app_lite feature lists of the spec's appendix A) against `safe_ml.score_from_spec` and the
  pipeline's `predict_proba` (within 1e-9; every weight non-zero), the feature counts, registry coverage of every
  base feature, the file layout (`version`, `input_units`, `person_baseline`), and the unit notes.
- `test_replay_e2e.py` (generator `tests/replay_e2e_synth.py`): two synthetic persons as zip exports with raw watch
  minutes (acc, gyr in rad/s, grav, hra, ppgr with the pulse on `v1`, prs, lux, stp) driven by one beat train, plus
  beats, motion, moments and RANDOM, ALERT and MANUAL surveys. Person A: rest, three stress episodes at rest, an
  exercise bout and a post-exercise HR tail. Person B: a resting HR 12 bpm higher, three stress episodes. With an
  app_field model file built in the test (only the pulse HR excess carries weight), it checks: the rule fires in
  every stress episode and in the tail, not in the exercise; app_field the same (the tail false alarm); `+mute`
  removes the tail alert and keeps every stress alert; `+persist+cooldown` leaves one alert per episode; for B the
  general filtered model flags rest RANDOM surveys after the tuning point and `+personal` (negative offset, model
  threshold) flags fewer while keeping the stress surveys; personal and general are identical before the tuning
  point; and `run` on both persons exits 0 with no timestamp, folder name or long list in the report. It uses
  `raw.every_steps = 2` to keep the run near two minutes.
- `test_replay_ppg_scan.py`: the PPG channel scan on hand-built ppgr and hra streams (the pulse channel matches the
  watch, noise and constant channels do not), causality at t, steps without ppgr samples skipped, the report section
  with k-suppression and its table, and the no-row-leak check on a run with sentinel values.

All recordings in the tests are generated at run time in a temporary folder.
