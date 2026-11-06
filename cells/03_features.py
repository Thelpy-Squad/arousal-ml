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
# - Which HRM column is heart rate: _TBD_
# - Windows to drop (coverage rules): _TBD_
# - PPG quality (valid IBI share) and whether HRV is usable: _TBD_
# - Is motion a shortcut for arousal (exertion check): _TBD_
# - Features to drop (all-NaN, constant, leakage): _TBD_
