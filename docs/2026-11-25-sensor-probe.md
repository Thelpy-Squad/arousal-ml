# Sensor probe: Galaxy Watch 8 (2026-11-25)

Watch: SM-L325F, Android 16 / API 36, build `L325FXXU3AZB4`. Samsung Health Sensor SDK 1.4.1 (service `1.4.01.00`).
Probe: debug-only activity in `thelpy_mobile_and_wearOS`, `wear/src/samsungDebug/.../probe/SensorProbeActivity.kt`.
It measured each sensor for 60 s, one at a time, then all of them together for 60 s, with a partial wake lock and the
screen on. Raw report: `2026-11-25-sensor-probe.json` (rates and ranges only, no personal data).

**Caveats:**
- The watch lay on its wireless charger and was not worn. Heart rate and PPG values are off-skin (HR 0 bpm, accuracy
  −1), so only the rates and channel shapes are meaningful.
- **Health Sensor Service developer mode was off.** Every Samsung SDK tracker returned `SDK_POLICY_ERROR`, and skin
  temperature returned `PERMISSION_ERROR`. So none of the SDK trackers (HR/IBI, EDA, ACC, PPG) was measured. This
  also blocks the app's *existing* HR/EDA/motion pipeline on this watch until developer mode is switched on (Settings →
  Apps → Health Sensor Service → tap the title ~10× → Developer mode).

## Results

"Requested" = sampling period asked for. "Measured" = (events − 1) / span of event timestamps. The combined run gave
the same rates (within 0.1 Hz) as the single runs for every sensor that delivered.

| Sensor | Available | Requested | Measured | Units / range note |
|---|---|---|---|---|
| Android accelerometer (LSM6DSV, FIFO 300) | yes | 50 Hz | **49.95 Hz** (median Δt 19.7 ms) | m/s² incl. gravity; at rest \|a\| ≈ 9.8 |
| Android gyroscope (LSM6DSO) | yes | 50 Hz | **49.92 Hz** | rad/s |
| Android gravity (AOSP virtual sensor) | yes | 50 Hz | **49.83 Hz** | m/s², \|g\| = 9.8067 |
| Android linear acceleration | yes | 50 Hz | 49.85 Hz | m/s² (not recorded; derivable) |
| Android pressure (LPS28DFW5) | yes | 1 Hz | **1.00 Hz** | hPa, one value (~1007.4) |
| Android light (STK31E15) | yes | 1 Hz | **7.1 Hz** (on-change sensor, ignores the request) | lux, one value |
| Android step counter | yes | on change | 1 event in 60 s (not walking) | cumulative steps since boot |
| Android heart rate ("HR Batch", wake-up and non-wake-up) | yes | 1 Hz | **1.00 Hz** | bpm + accuracy; off-wrist 0 bpm, accuracy −1 |
| Samsung vendor `hr_raw` (type 69682) | yes, **no developer mode needed** | 25 Hz | **24.98 Hz** (Δt 40.0 ms) | 16 ints per sample (sent as float bits). Off-wrist: `v1`, `v5` ≈ 2.09–2.12 M (ADC-like), `v0` 1–2, rest 0. Channel meaning undocumented |
| Samsung vendor `eda_raw` (69702), `skin_temp` (69686) | listed | 50 Hz / 1 Hz | — | `registerListener` refused (system-only) |
| SDK `HEART_RATE_CONTINUOUS` (HR + IBI) | in capability list | ~1 Hz | — | `SDK_POLICY_ERROR` (developer mode off) |
| SDK `EDA_CONTINUOUS` | in capability list | ~1 Hz | — | `SDK_POLICY_ERROR` |
| SDK `ACCELEROMETER_CONTINUOUS` | in capability list | ~25 Hz | — | `SDK_POLICY_ERROR` |
| SDK `PPG_CONTINUOUS` (green / IR / red / all) | **in capability list** | 25 Hz | — | `SDK_POLICY_ERROR` |
| SDK `SKIN_TEMPERATURE_CONTINUOUS` | in capability list | — | — | `PERMISSION_ERROR` |

Other facts that matter for recording:
- **No wake-up variant exists** for the accelerometer, gyroscope or gravity sensor. Gravity is computed by the Android
  framework on the main processor, and the gyroscope has no hardware FIFO. With the screen off they deliver only
  while the CPU is awake, so the test build holds a partial wake lock while it collects (debug builds only).
- The light sensor reports on change (~7 Hz in changing light) and ignores the 1 Hz request.
- Full SensorManager inventory, with min/max delay, FIFO and wake-up flags: `androidSensors` in the JSON.

## Verdict: can the watch reproduce the training sensor set?

**Mostly yes, through Android SensorManager, without the Samsung SDK.** Item by item, against the training set:

| Training stream | On the Watch 8 | Match |
|---|---|---|
| ACC x/y/z 50 Hz | Android accelerometer 50 Hz | **yes**. Units: training is likely Tizen m/s²; check the scale on dataset aggregates (\|a\| ≈ 9.8 at rest) |
| GYR x/y/z 50 Hz | Android gyroscope 50 Hz | **rate yes, units probably differ**: Android gives rad/s, Tizen gave °/s. Check training GYR magnitudes; if they are ~57× larger, convert (× 57.2958) in the replay |
| GRAV x/y/z 50 Hz | Android gravity 50 Hz | **yes** (m/s²) |
| HRM, 4 masked columns at 12.5 Hz | Android HR 1 Hz (bpm + accuracy); SDK HR ~1 Hz with IBI list (needs developer mode) | **no direct equivalent**. The rate differs (1 Hz vs 12.5 Hz), and the masked columns (`hrm_v1` …) cannot be mapped. Features built on HRM need a substitute (bpm from the Android or SDK HR, or from PPG) |
| HRM_RAW `light_intensity` 25 Hz (raw PPG) | vendor `hr_raw` 25 Hz (16 channels); SDK `PPG_CONTINUOUS` green 25 Hz expected | **rate yes; channel to be mapped**. Which `hr_raw` channel equals the training's single `light_intensity` must be checked on-wrist (look for a pulsatile 1–2 Hz component). Amplitude scale will differ from the older watch |
| PRESSURE, 4 columns at 1 Hz | Android pressure 1 Hz, 1 value (hPa) | **partly**: one column instead of four. Slope features work if the training column is hPa |
| LIGHT 1 Hz | Android light, on change (≤ ~7 Hz) | **yes after resampling** to 1 Hz (last value per second) |
| PEDOMETER (steps, walking/running steps, speed, distance, calories, freq, state) | Android step counter (cumulative steps) | **partly**: total steps only. Step gains per window work; walking/running split, speed and state do not |

Summary: motion at 50 Hz, raw PPG at 25 Hz, pressure, light and steps are all available. What differs:
1. Gyroscope units are probably rad/s vs °/s.
2. HRM has no 12.5 Hz, four-column equivalent.
3. Pressure and the pedometer give fewer columns.
4. The PPG channel mapping and amplitude are unverified.
5. Light reports on change.
6. Expect a device shift in PPG amplitude, as already flagged in the recon.

The model's `hrm_v1` feature and the richer pedometer features cannot be reproduced as they are. Option A from the
plan (a lite model on what the watch records) stays the safer choice.

## Still to measure (needs Maciej)
1. Switch on Health Sensor Service developer mode, wear the watch, and rerun the probe, for the SDK trackers and
   on-wrist PPG:
   `adb -s <watch> shell am start -S -n pl.thelpy.app/pl.thelpy.wear.probe.SensorProbeActivity --ei seconds 60`
   (≈ 21 min, screen on), then
   `adb -s <watch> exec-out run-as pl.thelpy.app cat files/probe/latest.json > 2026-11-2x-sensor-probe.json`.
   Single sensors: add `--es only samsung.ppg_green,android.hr_raw`.
2. On-wrist, find which `hr_raw` channel carries the pulse (from a short recording of the test build, offline).
