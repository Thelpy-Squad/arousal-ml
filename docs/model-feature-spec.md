# Model feature specification: app-lite, app-field and app-full (Step 7)

Written 2026-11-25. This is the reference for re-implementing the two candidate models outside Python: in the
offline **replay tool** (first) and later in **Kotlin** on the phone. The Python code is the source of truth:
`src/sensor_features.py` (features of one window) and `src/safe_ml.py` sections 14–15 (person baseline, model, export).
When this document and the code disagree, the code wins; fix the document.

The model files are `data/models/app_lite.json` and `data/models/app_full.json` (never git). They hold the feature
order, the imputer medians, the scaler, the coefficients, the intercept, the threshold and the HR-excess regressions.
`safe_ml.score_from_spec(spec, X)` is the reference scorer (numpy only); a port must reproduce its probabilities to
1e-9 on the same feature values.

## 1. The decision, end to end

At a decision moment `t` (the end of a window):

1. Take the sensor samples with timestamp `< t` (strictly before; nothing at or after `t`).
2. Compute the window features of section 3 (app-lite) or 4 (app-full) on the 150 s before `t`.
3. Add the person-baseline deviations (`*_pdev`, section 5).
4. Score with the model file (section 6): HR-excess step, impute, scale, logistic regression.
5. Alert when `p >= threshold` (class 1 = high arousal).

Everything in steps 1–5 is **causal**: it uses only data before `t`. The training features were recomputed this way
(Step 7, `kind="step7"` extraction), so the model and the app see the same definitions.

### Time segments (relative to `t`, in seconds)

| Name | Range | Used by |
|---|---|---|
| `pre` | `[-150, 0)` | both models (the main segment) |
| `early` | `[-150, -90)` | motion before the last 1.5 min (post-exertion), HR at the start |
| `last60` | `[-60, 0)` | app-lite only: the most recent minute |

A value belongs to a segment by its own time stamp: a per-second motion value by the start of its second, an IBI by
its **closing** beat, a raw sample by its sample time. Ranges include the lower bound and exclude the upper one.

### Units and missing values

- Acceleration in m/s² (gravity included in raw |a|). Heart rate in beats per minute, IBIs in ms.
- A feature that cannot be computed (no samples, too little signal) is **missing** (NaN / null). Never substitute 0
  unless this document says so: the model file's imputer replaces a missing value by the training median.

## 2. Inputs per model

| Model | Sensor inputs | Field-test source (docs/test-export-format.md) |
|---|---|---|
| app-lite | beats (IBIs with a validity flag); accelerometer reduced to one variance per second at ~25 Hz | `ibi.csv` / raw `ibi` (status 0 = OK); `motion.csv` (`ts,variance`) or raw `acc_s` |
| app-full / app-field | accelerometer 50 Hz, gyroscope 50 Hz (°/s), gravity 50 Hz, Samsung HR (bpm), raw green PPG 25 Hz, pressure 1 Hz, light, step counter | raw `acc`, `gyr`, `grav`, `hr`, `ppg`, `prs`, `lux`, `stp` |

## 3. App-lite features (20 model inputs)

What the current Thelpy watch already sends. Code: `sensor_features.app_lite_features`.

### 3.1 Motion: per-second variance of |a| (9 features)

Exactly the watch's `MotionReducer` (`wear/.../batch/MotionReducer.kt`):

- For each clock second `S` (timestamp truncated to the second): take the accelerometer samples whose time falls in
  `S`, magnitude `m = sqrt(x² + y² + z²)` (m/s², gravity included), and the **population** variance
  `v_S = Σ(m − mean)² / n`. One sample gives 0. A second with no sample gives no value.
- Training data: the dataset's ACC is 50 Hz, so it was first resampled to a uniform 25 Hz grid (linear interpolation
  between neighbouring samples; grid points inside a gap > 0.5 s are dropped), starting at the first sample.
  The watch samples at ~25 Hz natively, so it needs no resampling.
- A second belongs to a segment by its start `S − t`.

| Feature | Formula over the seconds of the segment (`v` = their variances) |
|---|---|
| `lite_mv_mean_pre` | mean(v) over `pre` |
| `lite_mv_p90_pre` | 90th percentile of v over `pre` (linear interpolation, numpy default) |
| `lite_mv_logmean_pre` | mean(log10(v + 1e-4)) over `pre` |
| `lite_mv_active_frac_pre` | share of `pre` seconds with v > 0.01 (m/s²)² (a per-second std above 0.1 m/s²) |
| `lite_mv_cov_pre` | (number of `pre` seconds with a value) / 150; 0 when the accelerometer ran but no second is in `pre`; missing when there is no accelerometer at all |
| `lite_mv_mean_early`, `lite_mv_active_frac_early` | as above over `early` |
| `lite_mv_mean_last60`, `lite_mv_active_frac_last60` | as above over `last60` |

A segment with no second gives missing values (except `lite_mv_cov_pre`).

### 3.2 Beats: heart rate and variability (11 features)

The watch gets IBIs from Samsung's HeartRateSet (`IBI_LIST` with `IBI_STATUS_LIST`). In the training data there are
no Samsung IBIs: the beats come from our own peak detector on the raw PPG (`HRM_RAW`, 25 Hz):

- resample to a uniform 25 Hz grid (gaps > 0.5 s stay empty); keep contiguous runs of at least 10 s;
- band-pass 0.7–3.5 Hz, Butterworth order 3, as second-order sections, **one pass** (`scipy.signal.sosfilt`), started
  in the steady state of the run's first value (`sosfilt_zi(sos) × x[0]`);
- peaks: `scipy.signal.find_peaks` with a minimum distance of 0.33 s and a prominence of 0.5 × std of the filtered run;
  peaks in the first 2 s of a run are dropped (filter start-up);
- IBI = time between consecutive peaks of one run, in ms (never across a gap).

**Validity (both sources):** an IBI is valid when 300 ≤ IBI ≤ 1500 ms and it differs from the previous IBI of the
same run by less than 30 % of that previous IBI (the first IBI of a run has no predecessor and passes this test).
On the watch, also require Samsung status 0 (OK). Only valid IBIs enter the features; `valid_ibi_frac` counts all.

For the IBIs whose closing beat falls in the segment, in time order (`g` = the valid ones, `hr = 60000 / g`,
`d = diff(g)` taken over consecutive valid IBIs of the segment):

| Feature | Formula |
|---|---|
| `lite_hr_mean_pre` | mean(hr) |
| `lite_hr_std_pre` | std(hr), population (ddof 0) |
| `lite_sdnn_pre` | std(g), sample (ddof 1); missing with < 2 valid IBIs |
| `lite_rmssd_pre` | sqrt(mean(d²)); missing with < 2 valid IBIs |
| `lite_pnn50_pre` | share of \|d\| > 50 ms |
| `lite_valid_ibi_frac_pre` | (number of valid IBIs) / (number of all IBIs) in `pre`; missing when `pre` has no IBI |
| `lite_n_beats_pre` | number of valid IBIs (0 when the PPG ran but none is valid) |
| `lite_hr_slope_pre` | least-squares slope of hr against the closing-beat time (s from t), × 60: bpm per minute |
| `lite_hr_mean_early` | mean(hr) over `early` |
| `lite_hr_mean_last60` | mean(hr) over `last60` |
| `lite_rmssd_last60` | sqrt(mean(d²)) over `last60` |

Known gap: Samsung's IBIs and our PPG peaks are different detectors. The field test must check (Q1) that the
distributions of `lite_hr_mean_pre` and `lite_rmssd_pre` from the watch match those from its raw PPG, and the repo
notes say ~84 % of daytime Samsung IBIs carry status −1 (`docs/2026-11-24-repo-recon.md`): expect many windows with
too few valid beats; the imputer then fills them with training medians.

### 3.3 Not a model input

`lite_check_acc_mag_median_pre` (median |a| in `pre`, a unit check: ~9.8 for m/s²) and `lite_err` (1 when the
extraction raised) are in the feature table only.

## 4. App-full features

The `pre_d3` features of the Step 4 final model, recomputed causally, minus the pedometer counters the field watch
does not have (only Android's cumulative step counter; `APP_FULL_EXCLUDE` in `safe_ml.py`). The exact list and order
is `input_features` in `data/models/app_full.json` (appendix A). Code: `sensor_features.window_features(..., causal=True)`.

Common rule: cut every stream at `t` first, then compute. Filters are one-pass (`sosfilt`) started in the steady state
of the run's first value.

| Family (names) | Sensor, rate, unit | Formula |
|---|---|---|
| `motion_linmag_{mean,std,p90}_{pre,early}` | ACC 50 Hz, m/s² | resample to a 50 Hz grid (linear; gaps > 0.5 s empty); per contiguous run of > 9 points, gravity = low-pass Butterworth order 2 at 0.3 Hz (one pass, per axis); linear magnitude = \|ACC − gravity\|; mean, std (ddof 0), 90th percentile over the segment's grid points |
| `motion_active_frac_{pre,early}` | ACC | per clock second, std (ddof 1) of the linear magnitude; share of seconds with std > 0.1 m/s² (seconds with one point are dropped) |
| `motion_gyro_{mean,std}_{pre,early}` | GYR 50 Hz, **°/s** (Android gives rad/s: multiply each axis by 57.2958 first) | magnitude sqrt(x²+y²+z²) of the raw samples; mean, std (ddof 0) |
| `motion_wrist_z_{mean,std}_{pre,early}` | GRAV 50 Hz | z / \|GRAV\| per sample; mean, std |
| `hrm_v1_{mean,std}_pre` | Samsung HR, bpm (dataset 12.5 Hz; field ~1 Hz) | values > 0 only (0 = no contact); mean, std (ddof 0) |
| `ppg_{hr_mean,hr_std,sdnn,rmssd,pnn50,valid_ibi_frac,n_beats}_pre` | raw PPG 25 Hz | the beats of section 3.2 (same names without `lite_`) |
| `pressure_v{1..4}_slope_pre` | pressure 1 Hz | least-squares slope of the value against time, per minute. The dataset has 4 unnamed columns; the field watch gives one hPa stream. **Unresolved:** which dataset column is hPa (see the report) |
| `light_{mean,std}_pre` | light 1 Hz, lux | log1p(max(lux, 0)); mean, std |
| `ped_steps_gain_pre` | step counter | sum of the positive increments of the cumulative count over the samples in `pre`, with the last sample before `pre` as the baseline when the window holds one (the training windows start at −150 s and the replay slices exactly `[t − 150 s, t)`, so in practice the first sample of `pre` is the baseline and its own increment is not counted); resets (negative steps) skipped; 0 when the counter exists but does not move |
| `cov_<S>_pre` | per sensor S | (samples in `pre`) / (nominal rate × 150 s); nominal rates: ACC, GYR, GRAV 50; HRM 12.5; HRM_RAW 25; PRESSURE, LIGHT 1 Hz |
| `gapmax_<S>_pre_s` | per sensor S | largest gap between consecutive samples in `pre`, in s |

Field-rate caveat: the field watch's HR stream is ~1 Hz, not 12.5 Hz, so `cov_HRM_pre` there is ~0.08 unless the
replay rescales it with the field nominal rate. Decide in the replay tool and record it; the model was trained on the
dataset's rates.

## 5. Person baseline (`*_pdev`)

For each base feature `c` listed in the model file's `person_baseline.columns`:

`c_pdev(t) = c(t) − median{ c(w) : w an earlier window of the same person, c(w) not missing }`

- "Earlier" = the window's moment is strictly before `t` (ties broken by recording order).
- Missing when fewer than `min_prior` (5) earlier non-missing values exist; the imputer then fills it.
- In training, the person's windows were the **survey moments** (one 5-min window per self-report, ~120 per person
  over months), never labels. In the app the natural equivalent is the median over the person's earlier survey-moment
  windows; using every 30 s window instead shifts the baseline towards rest. Pick one in the replay tool and keep it.

## 6. Scoring with the model file

Fields of `data/models/<name>.json` (format `thelpy-arousal-logreg`, version 1):

1. **HR excess** (`hr_excess`, may be null): for each `h` in `hr_cols`, fill a missing motion input `m` with
   `motion_impute[m]`, then `excess_h = h − (intercept_h + Σ_m coef_h[m] · m)`. Missing when `h` is missing.
   Feature name `<h>_excess`.
2. Build `x` in `feature_order` (= `input_features` + the excess names).
3. Missing `x_i` → `impute_median[i]`.
4. `z_i = (x_i − scaler_mean[i]) / scaler_scale[i]`.
5. `logit = intercept + Σ coef_i · z_i`; `p = 1 / (1 + exp(−logit))`.
6. Alert when `p >= threshold`.

The threshold was tuned for balanced accuracy on pooled out-of-fold predictions of 4/5-people fits and is applied to
the refit on all 130 CV people; the test people were never used.

## 7. Parity checks for a port (Q1 of the field-test plan)

- Unit: the reference scorer reproduces the sklearn pipeline to < 1e-9 (`reports/step7_export.json`,
  `parity_max_abs_diff`). A Kotlin port should match `score_from_spec` to 1e-6 on fixture rows.
- Features: run the Python feature code and the port on the same recorded raw windows; compare each feature
  (max absolute difference, and the share of windows where a missing/non-missing status differs).

## Appendix A: input features of the exported models

From the export run of 2026-11-25 (`reports/step7_export.json`: parity with sklearn 2.2e-16, decisions identical).
Three files in `data/models/`: `app_field.json` (64 inputs, threshold 0.51), `app_full.json` (76, 0.49) and
`app_lite.json` (40, 0.49). Each model's own `input_features` is the authoritative order. Every list below is the
base features. Then come their `_pdev` deviations (section 5), for every base feature whose name starts with `motion_`,
`ppg_`, `hrm_v1_`, `pressure_` or `ped_` (app_field and app_full), or with `lite_` (app_lite). Finally come the HR-excess
columns, computed inside the model file.

### A.1 Watch 8 sources and conversions (sensor probe, `docs/2026-11-25-sensor-probe.md`; units from `reports/step7_units.json`)

| Training stream | Galaxy Watch 8 source (field export stream) | Conversion before the feature code |
|---|---|---|
| ACC x/y/z, m/s², 50 Hz | Android `TYPE_ACCELEROMETER` (`acc`), m/s², 50 Hz | none (training \|a\| p50 9.90) |
| GYR x/y/z, **°/s**, 50 Hz | Android `TYPE_GYROSCOPE` (`gyr`), **rad/s**, 50 Hz | **× 57.2958** (training per-window median \|gyr\| p50 5.5, p75 26: degrees) |
| GRAV x/y/z, m/s², 50 Hz | Android `TYPE_GRAVITY` (`grav`), m/s², 50 Hz | none (training \|g\| 9.8067) |
| HRM_RAW `light_intensity`, 25 Hz | SDK `PPG_CONTINUOUS` green, 25 Hz (needs Health Sensor developer mode); fallback vendor `hr_raw` (type 69682) channel v5 when developer mode is off | as is. Only beat timing is used, so the amplitude scale does not matter |
| PRESSURE `v1`, hPa, 1 Hz | Android `TYPE_PRESSURE` (`prs`), hPa, 1 Hz | none (training v1 p50 1000.2 hPa; v4 is a duplicate, v2 altitude, v3 temperature) |
| LIGHT `light_level`, lux, 1 Hz | Android `TYPE_LIGHT` (`lux`), on change (≤ ~7 Hz) | resample to 1 Hz: the last value in each clock second |
| PEDOMETER `steps` (cumulative) | Android `TYPE_STEP_COUNTER` (`stp`), cumulative since boot | none; a reboot reset is a negative step and is skipped by the gain formula |
| HRM `v1` (Samsung HR, 12.5 Hz) | Android HR 1 Hz or SDK HR | **no equivalent**: not used by app_field |
| beats for app-lite | SDK `HEART_RATE_CONTINUOUS` IBIs (`ibi`, status 0 = OK; needs Health Sensor Service developer mode) | none |
| accelerometer for app-lite | SDK `ACCELEROMETER_CONTINUOUS` (`acc_s`, ~25 Hz) reduced on the watch (`motion.csv`), or raw `acc` at 50 Hz resampled to 25 Hz | none |

`cov_<S>_pre` uses the training nominal rates (ACC/GYR/GRAV 50, HRM_RAW 25, PRESSURE 1, LIGHT 1 Hz). The Watch 8 gives
the same rates (LIGHT after resampling), so no rescaling is needed for app_field.

PPG check (2026-11-26, 20 minutes on the wrist against the watch's heart rate, one-minute segments): `ppg` matched in
9 of 11 segments (median |diff| 2.0 bpm), `ppgr:v5` in 9 of 12 (2.2 bpm), `ppgr:v1` in 4 of 12 (20 bpm: not the pulse).

### A.2 app_field (Galaxy Watch 8 reproducible set; the recommended field model)

39 base features + 25 `_pdev` = 64 inputs; HR excess on `ppg_hr_mean_pre` and `ppg_rmssd_pre` against the 16 motion
features.

| Features | Sensor |
|---|---|
| `motion_linmag_{mean,std,p90}_{pre,early}`, `motion_active_frac_{pre,early}` | ACC |
| `motion_gyro_{mean,std}_{pre,early}` | GYR (°/s) |
| `motion_wrist_z_{mean,std}_{pre,early}` | GRAV |
| `ppg_{hr_mean,hr_std,sdnn,rmssd,pnn50,valid_ibi_frac,n_beats}_pre` | PPG pulse channel |
| `pressure_v1_slope_pre` | pressure (hPa) |
| `light_{mean,std}_pre` | light |
| `ped_steps_gain_pre` | step counter |
| `cov_{ACC,GYR,GRAV,HRM_RAW,PRESSURE,LIGHT}_pre`, `gapmax_{same}_pre_s` | each stream's timestamps |

### A.3 app_full (all dataset sensors; not reproducible on the Watch 8 as is)

app_field plus `hrm_v1_{mean,std}_pre`, `cov_HRM_pre`, `gapmax_HRM_pre_s`, and `pressure_v{2,3,4}_slope_pre`
(46 base + 30 `_pdev` = 76 inputs). Its HR excess uses `hrm_v1_mean_pre`, `ppg_hr_mean_pre` and `ppg_rmssd_pre`.

### A.4 app_lite (what the current Thelpy app sends)

The 20 features of section 3, each with its `_pdev` (40 inputs); HR excess on `lite_hr_mean_pre` and `lite_rmssd_pre`
against the 8 `lite_mv_*` features other than `lite_mv_cov_pre`.
