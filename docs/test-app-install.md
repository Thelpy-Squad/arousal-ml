# Arousal field test: installing the test apps (Linux)

For a tester who records data with a Galaxy Watch 8 and an Android phone. Both apps come from the branch
`feat/arousal-test` of `thelpy_mobile_and_wearOS`, **debug builds only** (the test exists only there; release builds
behave as on `main`). What gets recorded and how the export looks: `test-export-format.md`.

## 0. Before you start

- **Build both apps on the same computer.** The watch app and the phone app talk over the Wear Data Layer only when
  both are signed with the same key. A debug build is signed with the debug key of the computer that built it
  (`~/.android/debug.keystore`), unless the Gradle property `thelpy.debugKeystore` points to a shared team keystore.
  A phone app from computer A and a watch app from computer B never see each other, and nothing fails visibly: the
  watch just keeps its files. Check with `./scripts/check-signing.sh`: it must print `MATCH`.
- Computer: JDK 21 (`/usr/lib/jvm/java-21-openjdk`), Android SDK (path in `local.properties`, `sdk.dir=...`), `adb`
  from the SDK's `platform-tools` on the `PATH`.
- The Samsung Health Sensor SDK file `wear/libs/samsung-health-sensor-api-1.4.1.aar` (not in git; ask for it). Without
  it the `samsung` watch build does not exist.
- The watch and the computer on the same Wi-Fi network. The phone on USB.
- Every Gradle command below runs from the repository root, prefixed with `JAVA_HOME`:

```bash
cd thelpy_mobile_and_wearOS
git checkout feat/arousal-test
export JAVA_HOME=/usr/lib/jvm/java-21-openjdk
./scripts/check-signing.sh        # MATCH
```

If an app with the same package (`pl.thelpy.app`) is already installed with another key, the install stops with
`INSTALL_FAILED_UPDATE_INCOMPATIBLE`. Then `adb -s <device> uninstall pl.thelpy.app` (this erases that app's data:
export first if it holds test data) and install again.

## 1. Watch

### 1.1 Developer options and Wi-Fi ADB (once per watch)

1. Settings → About watch → Software → tap **Software version** 5 times ("Developer options" appears in Settings).
2. Settings → Connections → Wi-Fi → **on**, connected to the computer's network (the watch turns Wi-Fi off while it
   has Bluetooth, unless you switch it on here).
3. Settings → Developer options → **ADB debugging** on, then **Wireless debugging** on (allow it on this network).
   The screen shows the watch's connect address `IP:port`.
4. Pair once per computer: Wireless debugging → **Pair new device** shows a 6-digit code and a pairing `IP:port`
   (a different port). On the computer:

```bash
adb pair 192.168.1.40:37099        # pairing IP:port from the watch; type the 6-digit code
adb connect 192.168.1.40:41235     # connect IP:port from step 3
adb devices                        # the watch is listed as "device"
export WATCH=192.168.1.40:41235
```

The connect port changes whenever wireless debugging restarts: read it again on the watch and rerun `adb connect`.

### 1.2 Health Sensor Service developer mode (once per watch)

Settings → Apps → **Health Sensor Service** → tap the title about 10 times → **Developer mode** on. Without it the
Samsung SDK trackers (HR with IBI, EDA, the SDK accelerometer and PPG) return nothing; the Android sensors (motion
50 Hz, raw PPG `hr_raw`, pressure, light, steps, Android HR) still record. The watch app shows "Włącz tryb dewelopera
Health Sensor Service" when this is missing.

### 1.3 Install

```bash
ANDROID_SERIAL=$WATCH ./gradlew :wear:installSamsungDebug
```

Ends with `Installed on 1 device`. Open **Thelpy** on the watch, tap **Nadaj uprawnienia** and allow every
permission (body sensors, background reading, physical activity, notifications). Switch **Zbieraj dane** on. A
permanent notification "Thelpy zbiera dane z zegarka" shows that it records. Wear the watch snugly.

## 2. Phone

### 2.1 USB debugging (once per phone)

Settings → About phone → Software information → tap **Build number** 7 times. Settings → Developer options → **USB
debugging** on. Plug the phone in and accept the "Allow USB debugging?" prompt (tick "Always allow"). Check:

```bash
adb devices                        # the phone's serial is listed as "device"
export PHONE=<phone serial>
```

### 2.2 Install

```bash
ANDROID_SERIAL=$PHONE ./gradlew :app:installMockDebug -Pthelpy.realWatch=true
```

This is the mock backend (no server needed) wired to the real watch. The app is called **Thelpy Mock + zegarek**.
Without `-Pthelpy.realWatch=true` the phone uses simulated sensor data and ignores the watch.

### 2.3 Setup in the app

1. Onboarding: link with the code **`K7M4QX`** (shown as `K7M-4QX`).
2. Watch step (P06): the watch is found ("Połączono: <model>"). Skipped it? Later: Profil i prywatność → Zegarek →
   **Połącz zegarek**.
3. Consents (P07): switch on **Dane z czujników**. Without it the phone acknowledges the watch's data and throws it
   away (no data is stored). Later you can change it in **Profil i prywatność**.
4. Switch on **Powiadomienia**, and allow notifications when Android asks. The random surveys (about 6 a day for the
   first 14 days, then 3 a day, 08:00–21:00 outside quiet hours) and the moment surveys arrive as notifications;
   without them no survey is shown. If Android blocked them: Settings → Apps → Thelpy Mock + zegarek → Notifications.
5. Recommended: Settings → Apps → Thelpy Mock + zegarek → Battery → **Unrestricted**, so prompts and background jobs
   are not delayed.

A survey shows two sliders, **Pobudzenie** and **Nastrój**, with no starting value; it can be saved only after both
were touched.

## 3. Check that files arrive

The watch closes one raw file per minute and sends the waiting files when the phone is near (about every 5 min, at
most 60 files per send, so a backlog after a day away drains over the next hour or two). The phone acknowledges each
file it stored, and the watch then deletes it. The watch keeps unsent files for 24 h; the
phone keeps raw data 30 days.

- Watch: the status screen shows **Telefon: połączony**, **Ostatnia wysyłka: <time>** advancing, and **Czeka na
  wysłanie** staying low.
- Phone, over adb (debug builds allow `run-as`):

```bash
adb -s $PHONE shell run-as pl.thelpy.app ls -l files/arousal-raw/ | tail      # <windowStartMs>_<fileId>.csv.gz
adb -s $PHONE shell run-as pl.thelpy.app ls files/arousal-raw/ | wc -l        # grows by about 1 per worn minute
```

- Logs, if nothing arrives: `adb -s $WATCH logcat | grep -i -E "PhoneLink|Outbox|Raw|Ack"`.

Nothing arrives? Check, in order: `./scripts/check-signing.sh` prints `MATCH` (both apps built on this computer);
only one app with `pl.thelpy.app` on the phone; Bluetooth on and the watch paired with this phone in the Galaxy
Wearable app; **Dane z czujników** on; **Zbieraj dane** on the watch.

## 3a. Model verdicts (debug menu, section "Model")

The watch app also runs the arousal model (`app_field`) every 30 s and sends each verdict to the phone (acknowledged
like the files; the watch keeps unsent verdicts 24 h, the phone keeps them 30 days). On the phone, launcher entry
**Thelpy · debug** → section **Model** (below "Dane z zegarka") shows today's counts, always for every filter stage:
scored steps on the wrist, steps above the threshold, raw signals, after persistence, after persistence + mute, after
persistence + mute + cooldown (each also per hour of scored time), the last verdict and the last 20 raw signals with
the stages that kept them. Near midnight, a stage mark such as "+ wyciszenie" can refer to a raw signal of the previous day (the signal that a later alert belongs to; the counts go by the alert's own time). Only verdicts **on the wrist** count: the watch must not be charging and must have a
valid heart rate from the Samsung SDK in the last minute. Steps that were recorded but off the wrist (e.g. on the
charger) appear as a separate "Poza nadgarstkiem" count and are left out of everything else. **Without Health Sensor
developer mode (1.2) every step is off the wrist**, so every count except "Dzisiaj" and "Poza nadgarstkiem" stays at zero and no model survey is posted.

The switches only decide when the phone posts a model survey ("Jak się teraz czujesz?", trigger `MODEL` in the
export); they never change what is stored or counted:

| Switch | Default | Effect on the model survey |
|---|---|---|
| **Powiadomienia modelu** | off | on: a survey when a newly arrived verdict (within 5 min of now, by the phone's real time, on the wrist) is a signal after the filters below (the newest such one; its own notification, separate from the random surveys); quiet hours, the daily prompt limit (model surveys only) and 30 min after any survey still apply |
| **Wyciszenie po ruchu** | on | no signal for 10 min after a step with strong motion |
| **Trwałość 3 z 4** | on | a signal only when 3 of the last 4 steps were above the threshold |
| **Przerwa 30 min** | on | the next signal at least 30 min after the previous one |

The switches are saved on the phone and survive restarts. The watch never shows anything about the model.

## 4. Export

On the phone: launcher entry **Thelpy · eksport CSV** → confirm → share sheet. It writes one zip
`thelpy-arousal-<UTC stamp>.zip` with everything still kept on the phone, model verdicts included
(`model_verdicts.csv`; format: `test-export-format.md`). Send it
only to the algorithm team, through the agreed channel: it holds raw sensor data and survey answers.

For a large zip, pull it over USB instead of the share sheet (after starting the export in the app):

```bash
adb -s $PHONE shell run-as pl.thelpy.app ls cache/debug-export/
adb -s $PHONE exec-out run-as pl.thelpy.app cat cache/debug-export/<name>.zip > <name>.zip
```

Consecutive exports overlap; the replay tool deduplicates them.

The zip holds a full copy of the raw files, so the phone needs free space about equal to the raw data it keeps
(`adb -s $PHONE shell run-as pl.thelpy.app du -sh files/arousal-raw/`). Check the size after the first day and export
regularly rather than once at day 30.

## 5. Ending the test

- Watch: **Usuń dane z zegarka** deletes everything waiting on the watch (also the open raw minute).
- Phone: Profil i prywatność → **Usuń wszystkie moje dane** deletes the database (surveys, battery log, raw file
  index, model verdicts), the raw files and the last export from the phone. Export first.
