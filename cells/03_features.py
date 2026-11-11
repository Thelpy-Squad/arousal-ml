# Cells for the notebook, step 3: features from the sensor windows.
# Copy each block between "# %%" markers into its own notebook cell (in order, at the bottom).
# "# %% [markdown]" blocks go into Markdown cells: copy the text without the leading "# ".
# Do NOT run this file directly; it holds no results. Results live only in the notebook.

# %% [markdown]
# ## Step 3: Features from the sensor windows
#
# **Goal:** turn each 5-minute sensor window (centred on the self-report) into one row of
# features, and check signal quality before deciding on preprocessing.
#
# - **Input:** the raw events on the external drive (read one at a time, never copied).
# - **Output:** `data/processed/features.parquet`, one row per event (~17.4k), with labels
#   (`label_high`, `in_middle`), the split group (`group_id`, merged from folder + participant),
#   and ~170 features: motion (ACC − GRAV, gyro, wrist orientation), the 4 HRM columns, heart
#   rate and HRV from the raw PPG, pressure (stairs), steps, light, and coverage/gap flags.
# - **Never in the file:** folder hashes, participant IDs, comments, the old model's output.
# - **Quality report:** `reports/feature_quality.json` (aggregates only) — coverage, which HRM
#   column is heart rate, how well each feature separates high vs low arousal, and whether
#   motion is a shortcut (the exertion problem).

# %% Setup (re-run after every change in src/)
import sys, importlib
sys.path.insert(0, "/home/orion/Work/uni-ml-project/src")
import sensor_features, safe_ml as sm
importlib.reload(sensor_features)
importlib.reload(sm)
DATA_ROOT = "/run/media/orion/My Passport/LarField"
OUT_DIR = "/home/orion/Work/uni-ml-project/data/processed"
print("loaded, feature version", sensor_features.FEATURE_VERSION)

# %% Trial run on the first 300 events (~1 min): checks speed and signal quality first
res_trial = sm.build_features(DATA_ROOT, f"{OUT_DIR}/features_trial.parquet", n_jobs=4, limit=300)
print(res_trial)
rep_trial = sm.feature_quality_report(f"{OUT_DIR}/features_trial.parquet")
print("saved:", sm.save_report(rep_trial, "feature_quality_trial"))

# %% Full run (~10–30 min; resumable — if it stops, just run this cell again)
res = sm.build_features(DATA_ROOT, f"{OUT_DIR}/features.parquet", n_jobs=4)
print(res)

# %% Quality report on the full feature table
rep_feat = sm.feature_quality_report(f"{OUT_DIR}/features.parquet")
print("saved:", sm.save_report(rep_feat, "feature_quality"))

# %% [markdown]
# ### Findings and preprocessing decisions (filled in after reading the report)
# - **Table:** 17,418 events, 151 split groups. After the cut: 11,869 events, 72% high arousal.
# - **Which HRM column is heart rate:** `v1` = heart rate in bpm (median of window means ~82,
#   p05–p95 64–108). `v3` ≈ 730 on average = beat interval in ms (60000 / 82 ≈ 732), so it is
#   the same signal inverted. `v2` and `v4` are zero in nearly every window: drop them.
# - **Windows to drop (coverage rules):** coverage is good (median ~1.0). About 2.7% of windows have
#   < 80% coverage in the minutes before the report: drop them (or flag them, decided in step 4).
# - **PPG quality and HRV:** HRV (RMSSD, pNN50, SDNN) separates the classes about as well as
#   motion does (AUC ~0.59–0.60), but the valid-beat share has an AUC of 0.40: high-arousal windows have
#   *noisier* PPG. So PPG HRV probably partly measures motion artifacts. Keep it, but only next
#   to the motion features and the quality flag.
# - **Is motion a shortcut for arousal (exertion check): yes.** The 20 strongest single features are
#   almost all motion (AUC ~0.60–0.62), heart rate follows motion (Spearman 0.47), and heart rate
#   alone is weak (AUC 0.54). The motion effect also holds on SCHEDULED events (AUC 0.62),
#   so the old model's triggering isn't the cause. Hence: features for heart rate in excess of motion,
#   a per-person baseline, and false-positive rate reported separately on high-motion windows.
# - **Features to drop:** `hrm_v2_*`, `hrm_v4_*` (constant zero); `hrm_v3_*` duplicates `v1`.
