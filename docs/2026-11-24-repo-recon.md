# Repo recon (P0): putting the arousal model on the watch

Written 2026-11-24, read-only pass over the three app repos. Feeds `docs/2026-11-24-plan-model-to-watch-test.md`.

> **Status 2026-11-26.** This recon describes `main` as of 2026-11-24 and stays a snapshot. The branch
> `feat/arousal-test` of `M/` has since added, in debug builds only (`BuildConfig.AROUSAL_TEST`): the raw Android
> sensors and vendor PPG on the watch (`2026-11-25-sensor-probe.md`), per-minute gzip raw files sent over
> `ChannelClient` (not messages), arousal/valence sliders with no initial value, random survey prompts, a phone
> battery log, 30-day raw retention and a zip export (`test-export-format.md`). Install and setup:
> `test-app-install.md`. Release builds of the branch behave as `main`.

Path prefixes: `M/` = `thelpy_mobile_and_wearOS`, `B/` = `thelpy_backend`, `W/` = `thelpy-web`, `ML/` = `uni-ml-project` (all under `/home/orion/Work/thelpy/`). Refs are `file:line` on the checked-out branch (M `main`, B `main`, W `master`) unless a branch is named. "Inference" marks a claim not stated in the code.

## TL;DR (what changes the plan)

- The watch app is **Wear OS on a Galaxy Watch 8/9** with the **Samsung Health Sensor SDK 1.4.1**. It reads only **heart rate (IBI list), EDA and the accelerometer (~25 Hz)**, and reduces the accelerometer to one variance per second on the watch. It reads no gyroscope, gravity, raw PPG, pressure, light or pedometer. Our 87 features need all of those.
- **No old model is in any repo.** There is no `highArousalProbability`, `emotionThreshold` or `ML_MODEL` anywhere. Today's detector is a threshold rule (low RMSSD and high HR against a personal baseline). The dataset came from a different app. Inference: probably a Tizen-era study app, since the sensor names `HRM`, `HRM_RAW` and `PEDOMETER` match Tizen's.
- **The app has hard rules against the plan:** "No AI/ML in the app", "the watch does no analysis", and "raw sensor data never leaves the phone". A build test also enforces an outbound-data allowlist. The team owns `:core:sensing` and `:wear` (CODEOWNERS). A test branch can work around this for Maciej's own data, but merging needs the team to agree.
- **There are no arousal/valence sliders and no random surveys.** The app's "survey" is a moment prompt ("Opisz teraz") that asks for free text plus feelings chips, and a daily 1–5 mood face. Sliders and random prompts must be built.
- **There are good hooks for the work:** a pluggable `StressDetector` binding, a `DetectionOrchestrator` that already applies a 30-minute cooldown, a daily limit, quiet hours and a learning period, 60 s windows every 30 s, and a debug-only CSV export of raw samples. The export is the one allowed way data leaves the phone, so it is the natural shadow-log exit.

---

## 1. Platforms and stack

**Watch (`M/wear`)**
- Wear OS app, Kotlin, Compose for Wear, Hilt, Room outbox, Gradle Kotlin DSL (`M/wear/build.gradle.kts:1-66`, `M/build-logic/convention/src/main/kotlin/WearApplicationConventionPlugin.kt:23-61`).
- The SDK levels are minSdk 30, compileSdk 36 and targetSdk 36 (`M/build-logic/convention/src/main/kotlin/pl/thelpy/convention/KotlinAndroid.kt:14-18`). The Samsung manifest comment says Wear OS 6 is API 36 (`M/wear/src/samsung/AndroidManifest.xml:4-7`).
- **Samsung Health Sensor SDK 1.4.1** is a licensed `.aar` at `wear/libs/samsung-health-sensor-api-1.4.1.aar`. It is gitignored and **not present** in this checkout (`wear/libs` does not exist). Without it the `samsung` variants are disabled (`M/wear/build.gradle.kts:23-36`). The repo does not use Health Services.
- There are two flavors: `sim` (synthetic sensors, the one CI builds) and `samsung` (real trackers) (`WearApplicationConventionPlugin.kt:27-51`).
- applicationId is `pl.thelpy.app`, the same as the phone's, which the Data Layer needs (`M/wear/build.gradle.kts:10-12`).
- Watch models: **Galaxy Watch 8/9** (`M/README.md:4`, `M/CLAUDE.md:4`). The real-device findings were recorded on a Galaxy Watch 8 (`M/docs/agent/DECISIONS.md:89`).

**Phone (`M/app`, `M/core/*`, `M/feature/*`)**
- Native Android, Kotlin 2.3, Jetpack Compose, Hilt, Room on SQLCipher, WorkManager, Retrofit (DTOs generated from OpenAPI), AGP 8.13, Gradle 8.14.6 wrapper, JDK 21 (`M/README.md:21-43`, `M/docs/ARCHITECTURE.md:27-34`).
- Flavors: `mock`/`remote` × debug/release. `remoteDebug` is the variant that talks to a real watch (`M/README.md:45-75`).
- `:core:sensing` is pure JVM Kotlin (the signal pipeline and detector) (`M/docs/ARCHITECTURE.md:20,33`).

**Backend (`B/`)**
- Spring Boot 4.1.2, Java 21, Gradle (Groovy), JPA, Spring Security with JWT (jjwt 0.12.6) (`B/build.gradle:1-40`).
- The database is H2 file storage in dev (`B/src/main/resources/application.properties:4`) and PostgreSQL in the `prod` profile, configured through env vars (`B/src/main/resources/application-prod.properties:1-7`).
- It ships as a Docker image (`B/Dockerfile`, `SPRING_PROFILES_ACTIVE=prod`, port 8080).
- The last commit says "Added changes required to use EC2 and RDS" (2026-11-23). That is the only AWS evidence: there is no AWS SDK or AWS config in the code.

**Therapist web (`W/`)**
- Next.js 16.4.2, React 19.3.1, TypeScript, npm (`W/package.json`).
- `master` runs on mock data. The HTTP client is a stub that throws `not_implemented` (`W/README.md:47-48`, `W/src/lib/api/http.ts:5-30`).
- The real backend calls live on the unmerged branch `origin/feature/backend-integration` (2026-11-21).

## 2. Sensors read by the watch

| Tracker (Samsung SDK type) | What is kept | Rate | Ref |
|---|---|---|---|
| `HEART_RATE_CONTINUOUS` | 0–4 IBIs per data point plus an IBI status each (no HR bpm value is used) | ~1 data point/s | `M/wear/src/main/kotlin/pl/thelpy/wear/sensing/Readings.kt:16-29`, `.../samsung/.../SamsungDataPoints.kt:33-43` |
| `EDA_CONTINUOUS` | skin conductance plus status | ~1 Hz | `Readings.kt:31-39`, `SamsungDataPoints.kt:45-53` |
| `ACCELEROMETER_CONTINUOUS` | x, y, z converted to m/s², then **reduced on the watch** to the population variance of \|a\| per second | ~25 Hz in, 1 value/s out | `SensorTrackers.kt:29-30`, `SamsungDataPoints.kt:14-18,55-65`, `M/wear/src/main/kotlin/pl/thelpy/wear/batch/MotionReducer.kt:8-20` |

- The trackers are defined in one enum, so there are only these three kinds (`SensorTrackers.kt:21-31`, `SamsungTrackerBackend.kt:143-149`). The planning doc says the same (`M/Thelpy_plan implementacji_(mobile PoC_MVP).md:182`).
- **Not read:** gyroscope, gravity, raw PPG, pressure, light, pedometer, skin temperature.
- **Continuous, not bursts.** Collection runs while the user's "Zbieraj dane" toggle is on, and that toggle is off by default (`M/docs/agent/reports/WEAR_REPORT.md:21`).
- With the screen off, the Samsung SDK buffers HR and EDA (~35 points) and drops the rest. The app works around this by calling `flush()` on each accelerometer delivery (~12 s), at most once every 10 s (`M/docs/agent/DECISIONS.md:89`, `SamsungTrackerBackend.kt:26-28,121-135`, `TrackerFlushThrottle.kt:5-33`).
- Data quality on the real Watch 8: by day 84% of beats carry Samsung IBI status −1 and are rejected, and only 5–8% of daytime 60 s windows are valid (`M/docs/agent/DECISIONS.md:95,98`).
- An accelerometer scale factor that was unconfirmed in the code was later judged plausible from night noise (`SamsungDataPoints.kt:14-18`, `M/docs/agent/BLOCKERS.md:20`).

## 3. Data flow: watch → phone → backend

**Watch → phone**
- **Transport:** Wearable Data Layer `MessageClient.sendMessage` to the paired phone node only. That node must advertise capability `thelpy_phone` and have `isNearby == true`, and the cloud relay is never used (`M/wear/src/main/kotlin/pl/thelpy/wear/link/DataLayerSender.kt:21-22,34,53`).
- The watch has no INTERNET permission (`M/wear/src/main/AndroidManifest.xml:7-11`).
- **Batching:**
  - 60 s batches aligned to whole minutes (`BatchBuilder.kt:14-19`, `WearConfig.kt:18-19`).
  - Batches are stored in a Room outbox (`wear/schemas/pl.thelpy.wear.outbox.OutboxDatabase/1.json`: `pending_batch`, `pending_mark`, `outbox_counter`) and kept for 24 h (`WearConfig.kt:21-22`).
  - Sends are bundled about every 5 min (`WearConfig.kt:11`, `FlushPolicy.kt:28-45`).
  - A moment mark or opening the app sends at once (`FlushPolicy.kt:43`).
  - The phone acks each batch on `/thelpy/ack`, and unacked batches are resent (`M/docs/ARCHITECTURE.md:143-157`).
- **Wire format:** JSON `SensorBatch {batchId, deviceId, sentAt, ibi[{ts,ms,status}], eda[{ts,value,status?}], motion[{ts,variance}]}` (`M/core/model/src/main/kotlin/pl/thelpy/core/model/Watch.kt:24-54`, golden example `M/contracts/wear/sensor-batch.example.json`). A moment mark is `{id, ts}` on `/thelpy/moment-mark` (`M/docs/agent/SPEC.md:480-487`).

**Phone storage (all local, never uploaded)**
- Ingest is `LocalSensorRepository.ingest`:
  - Without the "Dane z czujników" consent the batch is acked and discarded.
  - The beat timeline is rebuilt (D-092).
  - Samples are stored, and the windows the batch touches are recomputed.
  - Detection is then queued (`M/core/data/src/main/kotlin/pl/thelpy/core/data/repository/SensorRepository.kt:96-146`).
- Room on SQLCipher (`M/docs/ARCHITECTURE.md:107-108`). The tables are in `M/core/database/schemas/pl.thelpy.core.database.ThelpyDatabase/2.json`:
  - Raw: `ibi_sample(ts, ibi_ms, status, seq)`, `eda_sample(ts, value)`, `motion_sample(ts, variance)`, `sensor_batch_receipt`.
  - Derived: `sensor_window(window_start, rmssd, mean_hr, eda_level, motion, valid)`, `baseline(...)`.
  - Moments: `moment(id, started_at, source, status, description, take_to_session, detector_version)`, `moment_feeling`, `moment_bucket(date, part_of_day, source, count, sync_state)`.
  - Ratings: `rating(date, face, ...)`, `rating_feeling`.
- Raw samples are kept 7 days (`M/core/data/src/main/kotlin/pl/thelpy/core/data/work/Workers.kt:84-89`).

**Phone → backend (HTTP/REST, Retrofit, JWT)**
- An explicit allowlist is enforced by a bytecode test (`OutboundDataAllowlistTest`, `M/docs/ARCHITECTURE.md:74-90`).
- The only stress-related upload is **moment bucket counts**: `PUT /patient/moment-stats/{weekStart}` with `buckets[].{date, partOfDay, source, count}`, only with the "Liczniki momentów" consent (`M/docs/ARCHITECTURE.md:70,82`).
- Uploads go through an outbox and `SyncWorker` (`M/docs/ARCHITECTURE.md:125-129`).

**Backend**
- `StressMoment` rows are per patient × week × date × part of day × source, with a count (`B/src/main/java/thelpy/thelpy_backend/entity/StressMoment.java:19-50`, `controller/StressController.java:26-38`).
- There are no sensor, survey or model endpoints (full list: `B/api-specification.yaml`, controller mappings).
- There is an SSE stream `GET /patient/events` (the "pub/sub") for config, tasks and sessions updates (`controller/PatientEventsController.java:26`, `events/PatientEventType.java:3-8`).
- **No cloud provider SDK** (Firebase, GCP or AWS) is in any repo. Firebase is explicitly banned on the phone (`M/CLAUDE.md:26`).

## 4. The old model

- **Not in any repo.** A grep for `arousal|emotionThreshold|binaryModelOutput|ML_MODEL|SELF_TRIGGERED|tflite|onnx|tensorflow` over all three repos finds only a PANAS comment, the emotion `valence` enum, and the ML ban list.
- There is no remote model endpoint and no TFLite or ONNX file.
- `MomentSource` has only `WATCH` and `MANUAL` (`M/core/model/src/main/kotlin/pl/thelpy/core/model/Moments.kt:7`). There is no `SCHEDULED`, `ML_MODEL` or `SELF_TRIGGERED`.
- **Today's detector is a hard-coded rule:** `NaiveStressDetector` needs ≥ 2 consecutive valid 60 s windows with `rmssd < median − 1.5·MAD` and `meanHr > median + 1.5·MAD`, and an EDA rise only raises the confidence (`M/core/sensing/src/main/kotlin/pl/thelpy/core/sensing/NaiveStressDetector.kt:9-27`, `M/core/sensing/README.md:6-11`). It is bound in `M/core/data/src/main/kotlin/pl/thelpy/core/data/di/DataModule.kt:127`.
- **Conclusion:** the `binaryModelOutput` in the dataset came from another system, not from these repos. Inference: the dataset's sensor set (HRM at 12.5 Hz, HRM_RAW at 25 Hz, PRESSURE, LIGHT, PEDOMETER, GRAV) matches Tizen sensor names, so it is likely an older Tizen Galaxy Watch study app. This app cannot "simply replace" the old model in place.

## 5. Surveys

- **There is no arousal/valence survey anywhere.**
- **Watch-detected moment:**
  1. `DetectionWorker` runs after each stored batch (`M/core/data/src/main/kotlin/pl/thelpy/core/data/work/DetectionWorker.kt:33-60`).
  2. `DetectionOrchestrator` applies, in this order: sensor consent and learning period, then a 30-minute cooldown against any moment, then the daily prompt limit, then quiet hours, "only record", age over 15 min, and notifications being off (`M/core/data/src/main/kotlin/pl/thelpy/core/data/sensing/DetectionOrchestrator.kt:67-186`).
  3. If none of these blocks it, a P15 notification "Opisz teraz" is shown (`ThelpyNotifier.kt:95`); otherwise the moment is stored silently as "Do opisu".
- **Manual moment:** the watch tile "Oznacz moment" creates a `MANUAL` moment and never prompts (`SensorRepository.kt:148-151`).
- **The answer** is a free-text description, a set of feelings (10 pleasant and 10 difficult, PANAS-inspired, D-095) and "take to session". It is stored in Room `moment` and `moment_feeling` (`Moments.kt:12-23`) and **never leaves the phone**; only bucket counts do.
- **Daily mood rating:** a face 1–5 plus feelings (`M/core/model/src/main/kotlin/pl/thelpy/core/model/Rating.kt:11-24`), with one inexact `AlarmManager` reminder per day (`M/core/data/src/main/kotlin/pl/thelpy/core/data/notifications/Reminders.kt:31-44`).
- **The therapist** sets the prompt limits from the backend config: `dailyPromptLimit`, `quietHoursStart` and `quietHoursEnd` (`B/src/main/java/thelpy/thelpy_backend/dto/config/MomentDefaultsDto.java:9-12`), plus `learningPeriodDays` (`M/core/data/.../mapper/NetworkMappers.kt:86`).

## 6. Battery

- A foreground service of type `health` with `START_STICKY` is restarted after boot (`M/wear/src/main/kotlin/pl/thelpy/wear/service/SensingService.kt:22-30,68,116-123`, `M/wear/src/main/AndroidManifest.xml:17-20,66-80`).
- **No wake locks and no exact alarms.** The final review confirmed this (`M/docs/agent/reports/WEAR_REPORT.md:88`), and a grep finds no `PowerManager`/`WakeLock` in the wear code. The safety loop is a coroutine delay (`SensingPipeline.kt:52-58`).
- Duty cycling of the radio: a bundled 5-minute send. Debug builds can override it to 1, 5 or 15 min (`WearConfig.kt:5-16`).
- Duty cycling of the sensors: none. The trackers are continuous, and the only work-around is the throttled flush (see §2).
- The watch already cuts data by reducing the accelerometer to 1 value/s (`MotionReducer.kt`).
- **Battery has not been measured** (`M/docs/agent/reports/WEAR_REPORT.md:34`). A ready procedure exists: **B-1**, two 24 h runs (1-minute vs 5-minute send), with `scripts/wear-device.sh battery-reset|battery-report` and a provisional pass of ≤ ~3.3 %/h (`M/docs/agent/WEAR_DEVICE_CHECKS.md:316-365`, blocker B-012).
- No code reads the battery level (no `BatteryManager` anywhere).

## 7. Therapist web app

- **What it shows** for patients (on `master`, mock data):
  - list, pairing code (T03), config and widgets (T04), homework (T05), session view with shared notes (T06), end therapy (T07), calendar;
  - a **stress-moments** tab: stat cards, moments per day as bars (watch vs manual) and a part-of-day heatmap, polled every 30 s (`W/src/features/stress-moments/StressMomentsScreen.tsx:19-27`, `W/src/lib/api/types.ts:146-149`).
- **Not shown:** alerts, survey answers or raw data. The backend has none of these (§3).
- **Endpoints**, from the branch `feature/backend-integration` `src/lib/api/http.ts`:
  - `/auth/login|google|logout|me`
  - `/patients`, `/patients/draft`, `/patients/{id}`, `/patients/{id}/end`, `/patients/{id}/pairing`
  - `/patients/{id}/config[/notes|/emotions|/tasks...]`
  - `/patients/{id}/tasks/progress`
  - `/patients/{id}/stress?from&to`
  - `/visits[...]`
- These match the backend's therapist routes (`B/.../config/SecurityConfig.java:76-78`, `/patients/**` needs role THERAPIST).

## 8. Testing and dev tooling

**Phone**
- `mockDebug` is the default (simulated watch, mock backend, link code in `M/README.md:77-84`). `remoteDebug` talks to the real watch.
- `-Pthelpy.realWatch=true` gives a mock backend with the real watch, so no backend is needed (`M/docs/agent/DECISIONS.md:86`, `M/docs/agent/WEAR_DEVICE_CHECKS.md:77-92`).
- The debug menu has watch scenarios, a `DebugClock`, "Symuluj moment", seed data and a baseline shortcut that skips the learning period (D-084) (`M/README.md:86-110`, `M/docs/agent/DECISIONS.md:88`).
- The debug-only **CSV export** shares `sensor_window` rows plus the raw `ibi`, `eda` and `motion` samples through the share sheet (`M/core/sensing/README.md:83-110`).
- `remoteDebug` logs API calls: `adb logcat -s ThelpyApi` (`M/README.md:126-127`).
- The quality gate is `bash ./scripts/verify.sh`. Tests run on the JVM (Robolectric, Roborazzi) (`M/README.md:129-165`).
- `:core:sensing` has a **golden-vector runner**: CSV windows plus expected candidates, applied to every `StressDetector` implementation (`M/core/sensing/README.md:16-81`). It is a ready pattern for the Q1 parity test.

**Watch**
- The `sim` flavor runs on synthetic signals.
- A debug panel shows samples/min per tracker, dropped counts and a send-interval override (`M/wear/src/debug/kotlin/pl/thelpy/wear/debug/*`, `M/docs/agent/reports/WEAR_REPORT.md:22`).
- Release builds have no logging, enforced by a test and R8.

**Installing on a physical watch (adb)** (`M/docs/agent/WEAR_DEVICE_CHECKS.md:22-92`, `M/CLAUDE.md:63-68`)
1. Enable developer options and Wi-Fi ADB on the watch, then `./scripts/wear-device.sh pair <ip:port>` and `connect <ip:port>`.
2. Turn on **Health Sensor Service developer mode** (tap the title ~10×). The SDK needs it for an app Samsung has not approved.
3. Set a **shared debug keystore** through the user-level Gradle property `thelpy.debugKeystore`, and check that `./scripts/check-signing.sh` prints `MATCH`. The keystore details are in `M/docs/agent/WEAR_DEVICE_CHECKS.md:114-150`; no values are copied here.
4. Install: `./gradlew :wear:installSamsungDebug` (needs the `.aar`) or `:wear:installSimDebug`, then `:app:installRemoteDebug` on the phone.

**README build steps:** JDK 21, Android SDK 36, then `./gradlew assembleMockDebug` (`M/README.md:21-43`). Backend: `./gradlew bootRun` with H2, or the Docker image with the env vars `SPRING_DATASOURCE_*` and `JWT_*`. There is no backend README. Web: `npm install && npm run dev` (`W/README.md`).

**Branches and last commits** (`git for-each-ref`, read-only)

| Repo | Branch | Last commit |
|---|---|---|
| mobile | `main` (only local branch) | 2026-11-20 |
| | `feat/api-logging` | 2026-11-20 |
| | `feat/calendar` | 2026-11-18 |
| | `feat/api-backend-1-1`, `chore/agent-pr-workflow` | 2026-11-15 |
| | `ci/parallel-jobs`, `fix/ci-setup-android` | 2026-11-06 |
| | `feat/panas-feelings` | 2026-10-27 |
| backend | `main` (EC2/RDS, SSE) | 2026-11-23 |
| | `fix/mobile-contract-dtos` | 2026-11-20 |
| web | `master` | 2026-11-05 |
| | `feature/backend-integration` (**not merged**) | 2026-11-21 |

- The last change to `:wear` or `:core:sensing` on mobile `main` was 2026-10-27.
- CI runs on pushes to `main` and `agent/mobile` and on PRs (`M/.github/workflows/android.yml:3-7`).
- The policy is no direct pushes to `main`: branch and PR only (`M/CLAUDE.md:36-38`).

## 9. Integration points for our model

**What fits today**
- The phone already makes **60 s windows every 30 s**, aligned to the epoch (`SignalPipelineParams.kt:54-55`; that file's `windowStep` default is 30 s). This matches the 30 s step of the plan.
- **Cooldown** (30 min), daily limit, quiet hours and learning period already exist in `DetectionOrchestrator` (`DetectionOrchestrator.kt:67-84,171-185`).
- `StressDetector` is a clean seam: `computeBaseline(history)` and `detect(windows, baseline)`, with `version` stored per moment (`M/core/sensing/src/main/kotlin/pl/thelpy/core/sensing/StressDetector.kt:15-33`). It is bound in `DataModule.kt:127`.

**What does not fit**
- `StressDetector` receives `SensorWindow(rmssd, meanHr, edaLevel, motion, valid)` (`M/core/model/.../Sensing.kt:15-28`), not raw streams. Our 87 features cannot come from those five numbers.
- The watch must send new sensor streams, and the wire contract must change. That contract is the shared `SensorBatch` plus golden fixtures (`Watch.kt:24`, `contracts/wear/`).

**Least-change placement (recommended for a test branch, e.g. `feat/arousal-shadow`)**
1. **Watch:**
   - Add tracker kinds. The Samsung backend gets a PPG kind, if the SDK offers it on the Watch 8 (check `getTrackingCapability()`, already called in `SamsungTrackerBackend.kt:137-140`).
   - A new `TrackerBackend` over Android `SensorManager` covers gyroscope, gravity, pressure, light and step counter. That is an inference: these are standard Android sensor types, availability on the Watch 8 is not checked.
   - The `SensorTrackers`/`TrackerBackend` split makes this additive (`SensorTrackers.kt:13-31`, `TrackerBackend.kt:8-47`).
   - Add the watch battery level to each batch. Nothing reads it today.
2. **Features:** choose between two options.
   - **A. Raw to the phone, features on the phone.** This keeps the "watch does no analysis" rule (`M/CLAUDE.md:49`) and gives the raw data for replay. It costs radio and a larger payload (§10).
   - **B. 30 s feature summaries computed on the watch.** This saves radio and matches the plan's suggestion, but breaks that rule and gives no raw data for replay unless it is also logged.
   - Recommendation: **A for the field test** (replay and parity need raw data anyway), and B later if Q5 shows a radio cost.
3. **Model + filter:**
   - A new pure-JVM module next to `:core:sensing` (for example `:core:arousal`) holds the feature port, the LR coefficients loaded from JSON, and the filter (activity mute, 3-of-4 persistence). It is pure Kotlin, so the golden-vector pattern gives the Q1 parity fixtures.
   - Its candidates go into the existing `DetectionOrchestrator` path, so the cooldown and limits are reused. Bind a second detector or a new orchestrator input next to `MomentDetection` (`M/core/data/src/main/kotlin/pl/thelpy/core/data/sensing/MomentDetection.kt:36-94`).
4. **Shadow log:**
   - Add a new phone Room table per 30 s window: `window_start`, the feature vector (JSON), the raw probability, motion, watch battery, phone battery, the filter decision and the detector version. Keep raw samples beyond 7 days on the test branch (`Workers.kt:89`).
   - **Export it through the existing debug-only CSV export** (D-090 path, `M/core/sensing/README.md:83-110`). That export is the one allowed exit for private data, and release builds lack it by design.
5. **Surveys:**
   - Add arousal/valence sliders (0–100) to the moment-description flow (`feature/moments`) on the test branch.
   - Add **random prompts** using the existing inexact-alarm reminder machinery (`Reminders.kt:40-44`).
   - Store the source (ALERT/RANDOM/MANUAL) on the answer. Today's `MomentSource` has only WATCH/MANUAL.
6. **For a test start the same day:** set `learningPeriodDays` to 0 or use the debug baseline shortcut. Without it, no automatic moments fire (`DetectionOrchestrator.kt:108-111`, `M/docs/agent/DECISIONS.md:88`).

## 10. Gaps and risks

**Sensors and features**
- **Most of the model's inputs are missing.** The 87 `pre_d3` features use:
  - motion: ACC linear magnitude, **gyroscope**, **gravity** wrist angle;
  - `hrm_v1` (a masked HRM column);
  - **raw-PPG** beat features (`ppg_hr`, `sdnn`, `rmssd`, `pnn50` and others);
  - **pressure** slopes, **light**, **pedometer** gains;
  - coverage and gap flags, plus person deviations and HR in excess of motion.

  Sources: `ML/reports/step6_deviation.json` → `features`, `ML/src/sensor_features.py:35-36,236-260`, `ML/src/safe_ml.py:2296,2347-2356`. The app reads none of the starred sensors (§2).
- **The accelerometer rate differs:** Samsung SDK ~25 Hz vs 50 Hz in training (`SamsungDataPoints.kt:14-18`, `sensor_features.py:35`). Android `SensorManager` might give 50 Hz; not checked.
- **Raw PPG access is unconfirmed.** It needs the Samsung SDK's PPG tracker to exist and be supported on the Watch 8, to run in developer mode, and to survive screen-off buffering like HR and EDA do (D-085). This has to be checked on the device.
- **`hrm_v1` has an unknown meaning** (the column names are masked). Its on-device equivalent cannot be chosen until that is resolved. This affects Q1 parity and needs to be confirmed or the feature dropped.
- **Device shift.** The training data most likely comes from another watch generation (inference, §4). PPG amplitude, light and pressure units, and the coverage features (`cov_*`, `gapmax_*` depend on rates) may shift. Expect worse scores than the test set. Consider retraining without device-specific features.
- **Non-causal filters.** The features use zero-phase `filtfilt` (`sensor_features.py:12-13`). A live pipeline must be causal, or the parity test must replay with the same offline code. Decide before P2.
- **Daytime signal quality.** Most daytime IBIs from the Samsung tracker are flagged unreliable (`DECISIONS.md:95,98`), and PPG-derived HRV will likely suffer the same way.

**Transport and battery**
- **Payload size.** One minute of 50 Hz × 3 axes × 3 IMU sensors is ~27k numbers before PPG, sent today as JSON over `MessageClient`. Data Layer messages have a size limit (verify), so raw streaming probably needs `ChannelClient`, smaller batches or compression.
- **Battery.** The baseline is unmeasured (§6). Adding continuous IMU and PPG and more radio will raise drain. Use the B-1 procedure for Q5.

**Rules, privacy and surveys**
- **Rules that contradict the plan** (`M/CLAUDE.md`):
  - "No AI/ML in the app" (`:30`), and the `StressDetector` KDoc demands explicit thresholds with no ML (`StressDetector.kt:8-9`).
  - `ForbiddenDependenciesTest` bans TF, ML Kit and MediaPipe (`M/app/src/test/kotlin/pl/thelpy/app/ForbiddenDependenciesTest.kt:121-126`). A hand-coded LR would not trip it, but it breaks the written rule.
  - "Watch does no analysis" (`:49`).
  - "Raw sensor data never leaves the phone" (`:19-25`).
  - CODEOWNERS = team on `/core/sensing/` and `/wear/` (`M/.github/CODEOWNERS:5-6`).
  - The plan's "alerts + survey answers to the cloud" also conflicts: only moment bucket counts may leave the phone (`M/docs/ARCHITECTURE.md:61-90`).
  - **Keep everything on a separate test branch and get the team's (Wojtek's) agreement before any merge.**
- **Consent and GDPR:**
  - Present: a sensor-data consent (default off), a moment-counter consent, delete-all including a backend hard delete "GDPR", an encrypted DB, `FLAG_SECURE`, 7-day raw retention, no backups, and a privacy audit (`M/core/model/.../Settings.kt:47,49`, `M/docs/agent/SPEC.md:244`, `B/.../service/PatientService.java:176`, `M/docs/agent/reports/PRIVACY_AUDIT.md`).
  - Open: blockers B-007 (sensor data kept after consent is withdrawn) and B-008 (retroactive counter upload) (`M/docs/agent/BLOCKERS.md:14-15`).
  - Not found: a DPIA, or any consent text for model-based inference or research data. That is fine for Maciej-only data; any other wearer needs this first, as the plan's "Parked" section already says.
- **Surveys must be built:** there are no sliders, no random prompts and no source field (§5). Without random prompts, missed stress (Q3/Q6) cannot be measured.

**Device and backend state**
- **The device path is only partly verified.** The device checks and the phone-to-watch end-to-end test are still listed as pending (`WEAR_REPORT.md:37-48`, B-002). Later decisions D-085 to D-094 show real Watch 8 recordings by Wojtek.
- The Samsung `.aar` is not in the repo, so it has to be obtained.
- **Backend AWS:** only the commit message mentions EC2/RDS. Nothing in the code needs changing for the field test, because the test does not touch the backend.
- The web app's real API client is still on an unmerged branch.
