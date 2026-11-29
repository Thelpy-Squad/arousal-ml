# Arousal field test: export format

Status: **draft 2026-11-25**, written before the app code. It is kept in step with the branch
`feat/arousal-test` of `thelpy_mobile_and_wearOS`. The replay tool reads exactly what is described here. Sections
marked *(probe)* are filled in from the sensor probe (`2026-11-25-sensor-probe.md`).

## How to get an export

On the phone (debug build of `feat/arousal-test`): launcher entry **"Thelpy · eksport CSV"** → confirm → share sheet.
With the arousal test on, it writes **one zip** (`thelpy-arousal-<UTC stamp>.zip`). For a large zip, pull it over adb
instead of the share sheet:

```bash
adb -s <phone> shell run-as pl.thelpy.app ls cache/debug-export/
adb -s <phone> exec-out run-as pl.thelpy.app cat cache/debug-export/<name>.zip > <name>.zip
```

The zip stores the raw files uncompressed inside (they are already gzip), so writing it needs free space on the
phone about equal to the raw data kept (not yet measured on a worn watch: check one minute file's size early in the
test; a rough estimate is 150–250 KB per minute, i.e. several GB after 30 days).

One export = one phone = one tester (a phone pairs with one watch at a time; when a watch moves to another tester,
that tester's phone records it). Each export contains everything still kept on that phone; consecutive exports
overlap, so deduplicate by the keys named below.

## Common conventions

- **Time zone:** every timestamp is UTC. Local time (for "waking hours" etc.) is Europe/Warsaw, converted by the reader.
- **Two timestamp formats:**
  - CSV tables at the zip root: ISO-8601 instant with `Z`, millisecond precision when the source has it
    (`2026-11-25T08:00:00.812Z`).
  - Raw watch files (`raw/`): integer **epoch milliseconds** (`1764057600812`), for size.
- Decimal separator `.`; no thousands separator. Empty cell = `null`.
- Every CSV has one header row. Rows sorted by their first time column, oldest first (raw files: see below).
- Encoding UTF-8, line ending `\n`.

## Zip layout

| Path in zip | Content | Key for dedup across exports |
|---|---|---|
| `manifest.csv` | one row: export metadata | — |
| `sensor_windows.csv` | existing per-window features (unchanged format, `core/sensing/README.md`) | `window_start` |
| `ibi.csv`, `eda.csv`, `motion.csv` | existing raw samples kept on the phone (unchanged format) | (`ts`, row content) |
| `moments.csv` | moments recorded by the app (no free text) | `id` |
| `survey_responses.csv` | every survey prompt and answer | `id` |
| `phone_battery.csv` | phone battery samples | `ts` |
| `raw_files.csv` | index of the raw watch files in `raw/` | `file_id` |
| `model_verdicts.csv` | verdicts of the arousal model running on the watch (every 30 s) | `t` |
| `raw/<window_start_ms>_<file_id>.csv.gz` | one gzip CSV per watch minute | `file_id` |

## manifest.csv

| Column | Type | Meaning |
|---|---|---|
| `exported_at` | ISO instant | when the export was written (phone clock) |
| `app_version` | string | `versionName` of the phone app |
| `branch_flag` | `true`/`false` | arousal test flag at export time |
| `install_at` | ISO instant | `firstInstallTime` of the phone app (day 0 of the random-prompt schedule) |
| `raw_retention_days` | int | how long raw data is kept on the phone (30 on this branch) |

## sensor_windows.csv, ibi.csv, eda.csv, motion.csv

The existing export files, renamed inside the zip, format unchanged (`thelpy_mobile_and_wearOS/core/sensing/README.md`,
"Debug CSV export"): `window_start,rmssd,mean_hr,eda_level,motion,valid`; `ts,ibi_ms,status`; `ts,value`;
`ts,variance`. On this branch the phone keeps these raw samples **30 days** instead of 7.

## moments.csv

The app's own moments (its threshold detector and manual marks). Descriptions and feelings are private free text and
are **not** exported.

| Column | Type | Meaning |
|---|---|---|
| `id` | string (UUID) | moment id; `survey_responses.moment_id` points here |
| `started_at` | ISO instant | start of the episode (WATCH) or the mark time (MANUAL) |
| `source` | `WATCH` / `MANUAL` | WATCH = the app's detector (an ALERT), MANUAL = "Oznacz moment" on watch or phone |
| `status` | `TO_DESCRIBE` / `DESCRIBED` | whether the user described it |
| `detector_version` | string or empty | `StressDetector.version` for WATCH moments |

## survey_responses.csv

One row per prompt (RANDOM, ALERT, MODEL) or per answer without a prompt (MANUAL, or an ALERT moment saved silently
and described later from the list).

| Column | Type | Meaning |
|---|---|---|
| `id` | string | row id. RANDOM: `random-<yyyy-MM-dd>-<index>` (Warsaw date, index 0..n-1 of the day's plan); ALERT/MANUAL: `moment-<moment id>`; MODEL: `model-<t>` (the verdict's `t` in epoch ms) |
| `trigger` | `RANDOM` / `ALERT` / `MANUAL` / `MODEL` | why the survey was shown |
| `moment_id` | string or empty | the moment answered (ALERT, MANUAL); empty for RANDOM and MODEL |
| `scheduled_at` | ISO instant or empty | RANDOM: planned time; ALERT/MANUAL: the moment's `started_at`; MODEL: the verdict's `t` |
| `prompted_at` | ISO instant or empty | when the notification was posted; empty when no notification was shown (MANUAL; ALERT saved silently) |
| `answered_at` | ISO instant or empty | first save of both sliders; empty = not answered (missed or dismissed) |
| `updated_at` | ISO instant or empty | last change of the answer (equals `answered_at` unless edited later) |
| `arousal` | int 0–100 or empty | slider "Pobudzenie": 0 = calm ("Spokój"), 100 = strongly activated ("Silne pobudzenie") |
| `valence` | int 0–100 or empty | slider "Nastrój": 0 = very unpleasant, 100 = very pleasant |

Sliders start with **no value**; the answer can only be saved after both were touched, so an answer of 50 was chosen,
never a default.

Random prompt plan: about 6 a day for the first 14 days after `install_at` (day 0 = install date, Warsaw), then 3 a
day; between 08:00 and 21:00 Warsaw and outside the user's quiet hours; at least 45 min apart. The times are drawn per
day from a seeded generator over the whole 08:00–21:00 window, so a day's times and ids depend only on the date;
quiet hours then remove the prompts that fall inside them, and the survivors keep their index (ids of a day can have
gaps, e.g. `-0`, `-2`, `-3`; changing quiet hours never renumbers or moves a prompt). A prompt is delivered by an
inexact alarm (up to ~10 min late; skipped if more than 1 h late, then the row does not exist). When one late alarm
finds two prompts due, only the later one is shown and stored; the earlier one has no row.

MODEL rows exist only when the tester switched on **Powiadomienia modelu** in the debug menu (section "Model",
`test-app-install.md`). When a message of verdicts arrives, the phone looks at the verdicts it newly stored that are on
the wrist and whose `t` is within 5 min of now, by the phone's real time (not the debug clock offset; a late backlog never prompts). Each of them that is a
signal kept by the filters switched on in that section, evaluated over the last 24 h of on-wrist verdicts (see
`model_verdicts.csv`), is a candidate; only the newest candidate of the message can prompt, and only outside the quiet
hours, within the daily prompt limit (counting MODEL prompts of the verdict's Warsaw day only) and at least 30 min after
the last survey prompt of any trigger. One row per verdict `t` at most; `scheduled_at` = that verdict's `t`. A MODEL
survey has its own notification, so it never replaces an unanswered RANDOM one. Known limit: a verdict delivered after a
later one can make the later one look like the start of a signal; the phone does not wait for stragglers. The replay
tool currently maps any trigger it does not know, `MODEL` included, to `OTHER` and counts it.

## phone_battery.csv

| Column | Type | Meaning |
|---|---|---|
| `ts` | ISO instant | phone clock |
| `level` | int 0–100 | battery percent |
| `charging` | `true`/`false` | plugged in or charging |

Sampled at most once per minute, whenever the app process is awake: on battery-change broadcasts while the process
runs, on every watch delivery (about every 5 min while the watch is near), and by a 15-min background job. So the
spacing is 1 min when the app runs, otherwise up to 15 min.

## raw_files.csv

| Column | Type | Meaning |
|---|---|---|
| `file_id` | string (UUID) | id given by the watch; unique |
| `window_start` | ISO instant | start of the watch minute the file covers (watch clock, aligned to the minute) |
| `received_at` | ISO instant | when the phone stored it |
| `source_node` | string | Wear Data Layer node id of the sending watch (stable per watch pairing) |
| `bytes` | int | size of the `.csv.gz` |
| `path` | string | path inside the zip, `raw/<window_start_ms>_<file_id>.csv.gz` |

## model_verdicts.csv

Debug field test of the step-7 logistic model (`app_field`) running on the watch. Every 30 s the watch scores the
150 s window ending at `t` and sends the verdict to the phone (Data Layer message, acknowledged; the watch keeps
unacknowledged verdicts 24 h). The phone stores each `t` once (a resent verdict keeps its first values) and keeps them
30 days, like the raw files. Not stored (but acknowledged, so the watch drops them): verdicts while the **Dane z
czujników** consent is off, verdicts with `t` more than 5 min ahead of the phone's real time (not the debug clock offset), and malformed verdicts whose
`t` is readable. Nothing is stored or acknowledged in the minute after "Usuń wszystkie moje dane".

| Column | Type | Meaning |
|---|---|---|
| `t` | ISO instant | end of the 150 s window (a multiple of 30 s, watch clock); unique |
| `probability` | float or empty | model probability (full precision, plain decimal); empty when the watch was not worn |
| `fired` | `true`/`false` | `probability >= threshold` of the model file, decided on the watch |
| `worn` | `true`/`false` | "recording": a raw watch minute started in `[t − 90 s, t)` (as in the replay; no on-wrist check) |
| `on_wrist` | `true`/`false` | the watch was not charging and had a valid Samsung SDK heart rate (bpm > 0, status not 0 or negative) in `[t − 60 s, t)`; decided on the watch. Without Health Sensor developer mode there is no SDK heart rate, so every step is `false` |
| `imputed` | int | model inputs (incl. the two `_excess`) that were missing and imputed |
| `motion` | float or empty | the replay's motion metric over `[t − 60 s, t)`, used by the activity mute; empty = no accelerometer data |
| `model_id` | string | `name` of the model file (e.g. `app_field`) |
| `model_version` | string | `version` of the model file |
| `compute_ms` | int or empty | the watch's compute time for the step (features + scoring) |
| `received_at` | ISO instant | when the phone stored it (phone clock) |
| `hr_bpm` | float or empty | the step's mean heart rate: the mean of 60000 / IBI over the valid inter-beat intervals whose closing beat lies in `[t − 150 s, t)`, i.e. the model's own `ppg_hr_mean_pre` (green PPG beats, not the Samsung SDK heart rate), rounded to 0.1 bpm on the watch; empty when the window had no valid beat, and for verdicts stored before this column existed (older watch or phone builds) |

Every step is scored whatever `on_wrist` says (`probability` and `fired` do not depend on it). The phone's counts,
filters and MODEL prompts use only the rows with `on_wrist = true`: the other rows are left out before the filters, so
they are gaps (never fire, never mute, break a run). Rows with `worn = true` and `on_wrist = false` (e.g. charging) are
shown as a separate count. To replay the phone's decisions, restrict to `on_wrist = true` first.

The phone's debug menu applies the replay filters to these rows exactly as `replay/filters.py` does (activity mute
10 min at motion > 10, persistence 3 of 4, cooldown 30 min; order mute → persistence → rising edges → cooldown; a
gap over 30 s breaks a run). Test of parity: the Kotlin port matches golden alert times generated with the real
`replay/filters.py` classes on synthetic sequences.

## raw/*.csv.gz — one watch minute

Gzip-compressed CSV. Header `stream,ts,v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15` (18 columns). One row
per sample. `ts` = sample time, **epoch ms UTC**. The value columns used depend on `stream` (unused ones are empty).

A file holds the samples that **arrived** on the watch during its minute. Sensors deliver in batches (Android sensors
up to ~2–5 s late by design; the Samsung SDK every ~1–12 s, longer with the screen off), so some `ts` fall before
`window_start`. Concatenate all files of a tester, **sort by (`stream`, `ts`)**, and drop exact duplicate rows (a file
is stored once, but a reader should not rely on it).

| `stream` | Source on the watch | `v0` | `v1` | `v2` | Units | Rate (probe, 2026-11-25) |
|---|---|---|---|---|---|---|
| `acc` | Android `TYPE_ACCELEROMETER` (LSM6DSV) | x | y | z | m/s², includes gravity | 50 Hz |
| `gyr` | Android `TYPE_GYROSCOPE` (LSM6DSO) | x | y | z | rad/s | 50 Hz |
| `grav` | Android `TYPE_GRAVITY` (AOSP virtual sensor) | x | y | z | m/s² (magnitude 9.8067) | 50 Hz |
| `prs` | Android `TYPE_PRESSURE` (LPS28DFW5) | hPa | | | hPa | 1 Hz |
| `lux` | Android `TYPE_LIGHT` (on-change; ignores the requested 1 Hz) | lux | | | lux | up to ~7 Hz when light changes |
| `stp` | Android `TYPE_STEP_COUNTER` | steps | | | cumulative steps since watch boot (resets at reboot) | on change |
| `hra` | Android `TYPE_HEART_RATE` ("Samsung HR Batch") | bpm | accuracy | | bpm; accuracy = Android `SENSOR_STATUS_*` (−1/0 = no contact or unreliable) | 1 Hz |
| `ppgr` | Samsung vendor sensor `com.samsung.sensor.hr_raw` (type 69682) | v0…v15 | | | 16 raw integers per sample (the sensor sends ints in float bits; written as ints). Meaning undocumented: off-wrist, `v1` and `v5` held ADC-like counts (~2.09–2.12 million), `v0` was 1–2, the rest 0. On-wrist, `v5` carries the pulse (2026-11-26); `v1` does not | 25 Hz |
| `acc_s` | Samsung SDK `ACCELEROMETER_CONTINUOUS` (the app's existing tracker) | x | y | z | m/s² (raw counts × 9.81 / 4095.94) | ~25 Hz (needs SDK developer mode) |
| `hr` | Samsung SDK `HEART_RATE_CONTINUOUS` | bpm | hr_status | | bpm; status as given by the SDK | ~1 Hz (needs developer mode) |
| `ibi` | same tracker, one row per interval | ibi_ms | ibi_status | | ms; status 0 = OK | per beat (needs developer mode) |
| `eda` | Samsung SDK `EDA_CONTINUOUS` | value | status | | µS (skin conductance, as given) | ~1 Hz (needs developer mode) |
| `ppg` | Samsung SDK `PPG_CONTINUOUS`, green only | green | green_status | | raw ADC counts | expected 25 Hz (not yet measured: needs developer mode) |
| `bat` | watch battery, at the end of each minute | level | charging | | percent; 1 = charging | 1 per minute |

Floats are written with at most 4 decimals; integers without decimals. Android sensor timestamps (boot-relative ns)
are converted to epoch ms on the watch with the offset between the wall clock and `elapsedRealtimeNanos` at delivery.

Differences from the training data: see the verdict in `2026-11-25-sensor-probe.md`.
