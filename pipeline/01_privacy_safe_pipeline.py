# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: uni-ml-project (3.13.15)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # University ML project: privacy-safe pipeline
#
# **Rule: no model (Claude or any LLM) sees a data row.**
#
# How this notebook keeps that rule:
# - The data is loaded **only inside this kernel**. No cell prints rows (`df.head()`, `df.sample()`, `print(df)` are banned here).
# - Everything that leaves the kernel goes to `reports/*.json` and is **aggregate only**: counts, quantiles p05–p95 (no min/max, those are single rows), categories with at least `K = 10` rows, model metrics.
# - Claude reads **only** `reports/*.json` and the code in `src/`. It is blocked from `data/` and `notebooks/` (see `.claude/settings.json` and `.claude/hooks/block_data_access.py`).
# - The logic lives in `src/safe_ml.py`, so Claude can improve the code without opening this notebook.
#
# **Flow:** 0 config → 1 load → 2 schema + profile reports → *ask Claude to read the reports* → 3 split → 4 compare models on validation → 5 one final test → 6 where the model runs.
#
# > Copilot / AI chat in VS Code: keep it off for this folder; it can send notebook outputs and open files to the cloud.

# %% [markdown]
# ## 0. Configuration
# Put your file in `data/raw/` and fill in the names below. Column names are fine to share with Claude; values are not.
# - `TARGET`: the column to predict.
# - `GROUP_COL`: who/what the rows belong to (user, session, device). If one person has many rows, set it: otherwise the same person lands in train and test and the score is inflated (leakage).
# - `TIME_COL`: set it if the model must predict the future from the past; the split becomes chronological.
# - `DROP_COLS`: columns that must not be features (IDs, timestamps, anything known only after the fact).

# %%
import sys, importlib
sys.path.insert(0, "/home/orion/Work/uni-ml-project/src")
import safe_ml as sm
importlib.reload(sm)
DATA_ROOT = "/run/media/orion/My Passport/LarField"
print("safe_ml loaded")

# %% [markdown]
# ## 1. Load (nothing is displayed)
# Only the shape is printed: a number, not a row.

# %%
rep_labels = sm.label_report(DATA_ROOT)
path = sm.save_report(rep_labels, "label_report")
print("saved:", path)

# %%
from IPython.display import display, Markdown
tables = sm.label_report_tables(rep_labels)
for name, table in tables.items():
    display(Markdown(f"**{name}**"))
    display(table)

# %%
import matplotlib.pyplot as plt
for fig in sm.plot_label_report(rep_labels):
    plt.show()

# %% [markdown]
# ## 2. Schema and profile reports
# `profile_report` classifies each column (numeric, categorical, datetime, identifier, free text) and computes aggregates:
# - **identifier / free text**: values never reported (names, emails, IDs, notes).
# - **numeric**: p05, p25, median, p75, p95, mean, std, skew, zero share, outlier share.
# - **categorical**: categories with ≥ K rows; rare ones only counted.
# - **datetime**: time span in days, not dates.
#
# The result is saved to `reports/profile.json`. Below you see only a count of column kinds.

# %%
profile = sm.profile_report(df, target=TARGET)
path = sm.save_report(profile, "profile")
print("saved:", path)
print(pd.Series([c["kind"] for c in profile["schema"]["columns"]]).value_counts().to_string())
print("task:", profile.get("target", {}).get("task"))

# %% [markdown]
# ### Checkpoint: ask Claude
# In the Claude session in this folder, say: *"Read reports/profile.json and propose preprocessing, the split and candidate models."*
# Claude answers from aggregates only. Change `DROP_COLS`, `GROUP_COL`, `TIME_COL` above if it spots leakage or IDs.

# %% [markdown]
# ## 3. Split: train / validation / test
# `split_data` picks the split from the config:
# - `TIME_COL` set → chronological 70/15/15 (past → future).
# - `GROUP_COL` set → group split: each person/session is in one part only.
# - otherwise → random 70/15/15, stratified by class for classification.
#
# **Train** fits models, **validation** picks the best one, **test** is used **once** at the end. The report shows sizes and class shares only.

# %%
train, val, test = sm.split_data(df, TARGET, group_col=GROUP_COL, time_col=TIME_COL, seed=SEED)
split = sm.split_report(train, val, test, TARGET, group_col=GROUP_COL)
sm.save_report(split, "split")
pd.DataFrame(split).T

# %% [markdown]
# ## 4. Preprocessing and model comparison (validation set)
# **Preprocessing** (in `build_preprocessor`, fitted on **train only**, so no information from val/test leaks in):
# - numeric: fill gaps with the median, then standardise;
# - categorical (≤ 50 categories): fill with the most common value, then one-hot; rare categories (< K) are merged.
#
# **Candidates**, smallest first because the app may run on a watch:
# | model | why |
# |---|---|
# | baseline (majority / mean) | the score to beat; if a model doesn't beat it, it learned nothing |
# | logistic / ridge regression | tiny, fast, interpretable, easy on Wear OS |
# | decision tree (depth 6) | tiny, readable rules |
# | random forest | strong on tables, larger |
# | hist gradient boosting | usually best on tabular data |
# | small MLP (64-32) | converts to TensorFlow Lite for the watch |
#
# For every model the table shows the metrics, fit time, **model size (KB)** and **latency per prediction (ms)**: the last two decide whether it fits on Wear OS.

# %%
num_cols, cat_cols = sm.feature_columns(profile["schema"], TARGET, drop=DROP_COLS + [c for c in (GROUP_COL, TIME_COL) if c])
print(f"{len(num_cols)} numeric, {len(cat_cols)} categorical features")

results, fitted = sm.compare_models(train, val, TARGET, num_cols, cat_cols)
sm.save_report({**results, "features": {"numeric": num_cols, "categorical": cat_cols}}, "results")
pd.DataFrame(results["val_results"]).T

# %% [markdown]
# ## 5. Final test (run once)
# Pick the model by the main validation metric (macro F1 for classification, MAE for regression), weigh size and latency, then score it **once** on test. Don't go back and tune after seeing this number, or the test stops being honest.

# %%
key, best_is_max = ("f1_macro", True) if results["task"] == "classification" else ("mae", False)
scores = {m: r[key] for m, r in results["val_results"].items()}
BEST = max(scores, key=scores.get) if best_is_max else min(scores, key=scores.get)
# BEST = "logistic_regression"   # <- override if a smaller model is almost as good
print("chosen:", BEST, key, scores[BEST])

final = sm.final_test(fitted[BEST], test, TARGET, num_cols, cat_cols)
sm.save_report({"model": BEST, **final}, "final")
final["test_metrics"]

# %% [markdown]
# ## 6. Where the model runs (Wear OS or not)
# Rough guide, to confirm with the numbers from step 4:
# - **On the watch**: logistic regression, a small tree or the small MLP. Export: `skl2onnx` → ONNX Runtime Mobile, or rebuild the MLP in Keras → TensorFlow Lite. Aim for under ~1 MB and a few ms per prediction.
# - **On the phone**: random forest / gradient boosting via ONNX; the watch sends features over the Wearable Data Layer.
# - **On a server**: anything; needs network and sends user data off the device, which conflicts with the privacy goal.
#
# Save the model file (if needed) into `data/processed/`, not `reports/`: a fitted model can hold training values (e.g. k-NN stores rows).

# %% [markdown]
# # 7 other cells

# %%
import sys, importlib
sys.path.insert(0, "/home/orion/Work/uni-ml-project/src")
import safe_ml as sm
importlib.reload(sm)
DATA_ROOT = "/run/media/orion/My Passport/LarField"
print("safe_ml loaded")

# %%
rep = sm.event_structure_report(DATA_ROOT)
path = sm.save_report(rep, "event_structure")
print("saved:", path, "| event dirs:", rep["n_event_dirs"], "| sampled:", rep["n_sampled"])

# %%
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

# %%
import sys, importlib
sys.path.insert(0, "/home/orion/Work/uni-ml-project/src")
import sensor_features, safe_ml as sm
importlib.reload(sensor_features)
importlib.reload(sm)
DATA_ROOT = "/run/media/orion/My Passport/LarField"
OUT_DIR = "/home/orion/Work/uni-ml-project/data/processed"
print("loaded, feature version", sensor_features.FEATURE_VERSION)

# %%
res_trial = sm.build_features(DATA_ROOT, f"{OUT_DIR}/features_trial.parquet", n_jobs=4, limit=300)
print(res_trial)
rep_trial = sm.feature_quality_report(f"{OUT_DIR}/features_trial.parquet")
print("saved:", sm.save_report(rep_trial, "feature_quality_trial"))

# %%
res = sm.build_features(DATA_ROOT, f"{OUT_DIR}/features.parquet", n_jobs=4)
print(res)

# %%
rep_feat = sm.feature_quality_report(f"{OUT_DIR}/features.parquet")
print("saved:", sm.save_report(rep_feat, "feature_quality"))

# %% [markdown]
# ### Findings and preprocessing decisions (filled in after reading the report)
# - Which HRM column is heart rate: _TBD_
# - Windows to drop (coverage rules): _TBD_
# - PPG quality (valid IBI share) and whether HRV is usable: _TBD_
# - Is motion a shortcut for arousal (exertion check): _TBD_
# - Features to drop (all-NaN, constant, leakage): _TBD_

# %% [markdown]
# ## Step 4a: Person split and pipeline check
#
# Decisions (CLAUDE.md, 17.11): D1 15% of people held out as test (used once, in Step 5), 5-fold
# stratified cross-validation by person on the rest; D4 drop windows with < 80% whole-window coverage;
# D5 exact-50 answers out of every score; D7 threshold tuned for balanced accuracy.
#
# - **Split:** one assignment person → test / fold0..fold4, saved to `data/processed/split.parquet`
#   (never to git) so every model uses the same people in the same parts.
# - **Split report** (`reports/split_step4.json`): people and rows per part, high-arousal share,
#   survey source share. Check: no person in two parts, similar shares in every part.
# - **Pipeline check:** always-"high" baseline + logistic regression on the `_pre` features,
#   trained with the instructor's cut, scored on the same validation rows.

# %% tags=["setup"]
import sys, importlib
sys.path.insert(0, "/home/orion/Work/uni-ml-project/src")
import pandas as pd
import safe_ml as sm
importlib.reload(sm)
FEATURES = "/home/orion/Work/uni-ml-project/data/processed/features.parquet"
SPLIT_PATH = "/home/orion/Work/uni-ml-project/data/processed/split.parquet"
table, prep_counts = sm.prepare_step4(pd.read_parquet(FEATURES))
print("saved:", sm.save_report(prep_counts, "step4_prepare"))

# %% tags=["step4-split"]
split = sm.make_split(table)
split_saved = sm.save_split(split, SPLIT_PATH)
split_rep = sm.group_split_report(table, split)
print("saved:", sm.save_report(split_rep, "split_step4"))
sm.split_report_table(split_rep)

# %% tags=["step4-check"]
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
split = sm.load_split(SPLIT_PATH)
features = sm.model_features(table.columns, segment="pre")
models = {"baseline_majority": DummyClassifier(strategy="most_frequent"),
          "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced")}
check = sm.cv_evaluate(table, split, features, models, train_cut="cut_square",
                       tune_metric="balanced_accuracy")
check_files = sm.write_comparison(check, "step4_check")
sm.comparison_table(check)

# %% [markdown]
# ## Step 4b: All models
#
# Same split and scoring as the pipeline check (balanced accuracy, threshold tuned per model).
# - **Main grid:** 8 models (baseline, logistic regression, decision tree, random forest, gradient boosting,
#   small MLP, linear SVM, RBF SVM) × two feature sets: `pre` (50 features before the report) and `pre_d3`
#   (+ per-person deviations, + heart rate in excess of what motion explains, fitted inside each fold).
# - **Variants** (logistic regression + gradient boosting): whole window (`all`, `all_d3`), and training with the
#   arousal-only cut or with no cut. All are scored on the same validation rows.
# - Results: `reports/step4_models.md` and `reports/step4_variants.md` (saved after every model).

# %% tags=["step4-models"]
split = sm.load_split(SPLIT_PATH)
# person baseline on the FULL table (before label-based row drops), then the same Step 4 preparation
raw = pd.read_parquet(FEATURES)
raw_d3, pdev_cols = sm.add_person_baseline(raw, sm.person_baseline_columns(raw.columns))
table_d3, prep_counts_d3 = sm.prepare_step4(raw_d3)
configs = [{"label": "pre", "feature_set": "pre", "train_cut": "cut_square", "models": sm.step4_models()},
           {"label": "pre_d3", "feature_set": "pre_d3", "train_cut": "cut_square", "models": sm.step4_models()}]
grid = sm.run_grid(table_d3, split, configs, "step4_models")
sm.grid_table(grid)

# %% tags=["step4-variants"]
def two_models():
    m = sm.step4_models()
    return {k: m[k] for k in ("logistic_regression", "hist_gradient_boosting")}

split = sm.load_split(SPLIT_PATH)
raw = pd.read_parquet(FEATURES)
raw_d3, pdev_cols = sm.add_person_baseline(raw, sm.person_baseline_columns(raw.columns))
table_d3, prep_counts_d3 = sm.prepare_step4(raw_d3)
variants = [{"label": "all", "feature_set": "all", "train_cut": "cut_square", "models": two_models()},
            {"label": "all_d3", "feature_set": "all_d3", "train_cut": "cut_square", "models": two_models()},
            {"label": "pre_d3_arousal_cut", "feature_set": "pre_d3", "train_cut": "cut_arousal", "models": two_models()},
            {"label": "pre_d3_no_cut", "feature_set": "pre_d3", "train_cut": None, "models": two_models()}]
grid_v = sm.run_grid(table_d3, split, variants, "step4_variants")
sm.grid_table(grid_v)

# %% [markdown]
# ## Step 4c: Tuning, pick one model, save it
#
# Five model families on `pre_d3`, 83 settings in total, scored on the same 5 folds (balanced accuracy, threshold tuned per setting).
# Pick rule: the best setting per family; among families within one standard error of the best, the smallest model.
# The chosen model is refitted on all CV people and saved to `data/models/` (never git).
# Results: `reports/step4_tuning.md` (all settings), `reports/model_comparison.md` (best per family), `reports/step4_final.json`.

# %% tags=["step4-tune"]
MODEL_PATH = "/home/orion/Work/uni-ml-project/data/models/step4_final.joblib"
split = sm.load_split(SPLIT_PATH)
raw = pd.read_parquet(FEATURES)
raw_d3, pdev_cols = sm.add_person_baseline(raw, sm.person_baseline_columns(raw.columns))
table_d3, prep_counts_d3 = sm.prepare_step4(raw_d3)
tuning = sm.run_grid(table_d3, split, sm.tuning_configs("pre_d3"), "step4_tuning")
tuning_saved = "reports/step4_tuning.json"

# %% tags=["step4-pick"]
# reads the saved tuning results back, so the pick and the refit run again without the 13-minute tuning
MODEL_PATH = "/home/orion/Work/uni-ml-project/data/models/step4_final.joblib"
split = sm.load_split(SPLIT_PATH)
raw = pd.read_parquet(FEATURES)
raw_d3, pdev_cols = sm.add_person_baseline(raw, sm.person_baseline_columns(raw.columns))
table_d3, prep_counts_d3 = sm.prepare_step4(raw_d3)
tuning = sm.load_grid("step4_tuning")
pick = sm.pick_final(tuning)
comparison_files = sm.write_model_comparison(tuning, pick)
chosen = pick["chosen"]
final = sm.fit_final(table_d3, split, "pre_d3", sm.tuned_estimator(chosen["family"], chosen["candidate"]),
                     chosen["threshold"])
model_saved = sm.save_final(final, MODEL_PATH)
summary_saved = sm.save_report(sm.final_summary(final, pick), "step4_final")
sm.model_comparison_table(tuning, pick)

# %% [markdown]
# ## Step 5: Test (run once)
#
# The saved model on the 21 test people, never seen before. Scores: cut rows (main), SCHEDULED only, all rows (realistic), arousal-only cut, false positives on high/low motion.

# %% tags=["step5-test"]
MODEL_PATH = "/home/orion/Work/uni-ml-project/data/models/step4_final.joblib"
split = sm.load_split(SPLIT_PATH)
raw = pd.read_parquet(FEATURES)
raw_d3, pdev_cols = sm.add_person_baseline(raw, sm.person_baseline_columns(raw.columns))
table_d3, prep_counts_d3 = sm.prepare_step4(raw_d3)
final = sm.load_final(MODEL_PATH)
test_scores = sm.test_evaluate(table_d3, split, final)
test_saved = sm.save_report(test_scores, "step5_test")
sm.test_table(test_scores)

# %% [markdown]
# ## Export: model bundle for download
#
# Writes `~/Downloads/uniml-model-results-2026-11-20.zip`: the final model without `train_groups` (and without the
# training motion quantile), a copy of `reports/results_report.md`, and a `MODEL_CARD.md`. The cell prints one line:
# the zip path and the kept key names.

# %% tags=["export"]
import sys, importlib
sys.path.insert(0, "/home/orion/Work/uni-ml-project/src")
import safe_ml as sm
importlib.reload(sm)
EXPORT_MODEL = "/home/orion/Work/uni-ml-project/data/models/step4_final.joblib"
EXPORT_REPORT = "/home/orion/Work/uni-ml-project/reports/results_report.md"
EXPORT_ZIP = "/home/orion/Downloads/uniml-model-results-2026-11-20.zip"
print(sm.export_model_bundle(EXPORT_MODEL, EXPORT_REPORT, EXPORT_ZIP))

# %% [markdown]
# ## Step 6 (side experiment): deviation detector, cross-validation only
#
# Does the watch catch arousal **outside the neutral band** (either direction), rather than high vs low?
# Class 1 = arousal < 40 or > 60, class 0 = arousal in [40, 60]; valence is not used. Variant a leaves exact-50
# answers out (D5), variant b keeps them as class 0. Same 5 person folds as Step 4; the test people are dropped
# first and never used. Models: logistic regression L1 C=0.1 (the final setting) on pre_d3 with and without
# |person-centred| heart-rate / motion / HR-excess features, and gradient boosting with them. The final model is
# not touched. Results: `reports/step6_deviation.md` (aggregates only).

# %% tags=["step6"]
import sys, importlib
sys.path.insert(0, "/home/orion/Work/uni-ml-project/src")
import pandas as pd
import safe_ml as sm
importlib.reload(sm)
FEATURES = "/home/orion/Work/uni-ml-project/data/processed/features.parquet"
SPLIT_PATH = "/home/orion/Work/uni-ml-project/data/processed/split.parquet"
split = sm.load_split(SPLIT_PATH)
raw = pd.read_parquet(FEATURES)
raw_d3, pdev_cols = sm.add_person_baseline(raw, sm.person_baseline_columns(raw.columns))
step6 = sm.run_step6(raw_d3, split)
step6_files = sm.write_step6_report(step6)
sm.step6_table(step6)

# %% [markdown]
# ## Step 7: app models (feature extraction, reads the external drive)
#
# One pass over the raw windows: the causal variant of the pre-window features (data cut at the moment, one-pass
# filters) and the app-lite features (beats + per-second variance of |a| at 25 Hz, as the Thelpy watch sends).
# Output: `data/processed/features_step7.parquet` (never git); counts only in `reports/step7_extract.json`.

# %% tags=["step7-extract"]
import sys, importlib
sys.path.insert(0, "/home/orion/Work/thelpy/uni-ml-project/src")
import sensor_features, safe_ml as sm
importlib.reload(sensor_features)
importlib.reload(sm)
DATA_ROOT = "/run/media/orion/My Passport/LarField"
OUT7 = "/home/orion/Work/thelpy/uni-ml-project/data/processed/features_step7.parquet"
res7 = sm.build_features(DATA_ROOT, OUT7, n_jobs=4, kind="step7")
print("saved:", sm.save_report(res7, "step7_extract"))

# %% [markdown]
# ## Step 7: app models (cross-validation only; the test people are never used)
#
# Same 5 person folds and protocol as Step 4 (D5, D7). Variants: the Step 4 final model recomputed; the causal full
# model (filters cut at the moment, running person baseline); app-lite (beats + per-second motion variance, as the
# Thelpy watch sends) with and without person baselines; app_field = the Galaxy Watch 8 reproducible set. Per-person tuning: after a person's first N surveys, their
# own intercept offset and threshold, scored on their later surveys only. Exertion false positives as in Step 4, plus
# post-motion windows. Results: `reports/step7_app_models.md` (aggregates only).

# %% tags=["step7"]
import sys, importlib
sys.path.insert(0, "/home/orion/Work/thelpy/uni-ml-project/src")
import pandas as pd
import sensor_features, safe_ml as sm
importlib.reload(sensor_features)
importlib.reload(sm)
FEATURES = "/home/orion/Work/thelpy/uni-ml-project/data/processed/features.parquet"
FEATURES7 = "/home/orion/Work/thelpy/uni-ml-project/data/processed/features_step7.parquet"
SPLIT_PATH = "/home/orion/Work/thelpy/uni-ml-project/data/processed/split.parquet"
split = sm.load_split(SPLIT_PATH)
step7 = sm.run_step7(pd.read_parquet(FEATURES), pd.read_parquet(FEATURES7), split)
step7_files = sm.write_step7_report(step7, verdict=sm.STEP7_VERDICT)
sm.step7_table(step7)

# %% [markdown]
# ## Step 7: sensor levels for the unit check (reads the external drive)
#
# 400 random windows: per pressure column, gyroscope, accelerometer, gravity and light, quantiles of the per-window
# median (k-suppressed). Decides which pressure column is hPa and the gyroscope unit. Saved to `reports/step7_units.json`.

# %% tags=["step7-units"]
import sys, importlib
sys.path.insert(0, "/home/orion/Work/thelpy/uni-ml-project/src")
import sensor_features, safe_ml as sm
importlib.reload(sensor_features)
importlib.reload(sm)
DATA_ROOT = "/run/media/orion/My Passport/LarField"
print("saved:", sm.save_report(sm.sensor_level_report(DATA_ROOT), "step7_units"))

# %% [markdown]
# ## Step 7 export: app models as JSON (for the replay tool and a Kotlin port)
#
# Refits app_field (the Galaxy Watch 8 set), app_full and app_lite on all CV people (never the test people) and writes
# `data/models/app_field.json`, `data/models/app_full.json` and `data/models/app_lite.json` (never git): feature order,
# imputer medians, scaler, coefficients, intercept, threshold.
# Feature formulas: `docs/model-feature-spec.md`. Counts and the parity check only in `reports/step7_export.json`.

# %% tags=["step7-export"]
import sys, importlib
sys.path.insert(0, "/home/orion/Work/thelpy/uni-ml-project/src")
import pandas as pd
import sensor_features, safe_ml as sm
importlib.reload(sensor_features)
importlib.reload(sm)
FEATURES = "/home/orion/Work/thelpy/uni-ml-project/data/processed/features.parquet"
FEATURES7 = "/home/orion/Work/thelpy/uni-ml-project/data/processed/features_step7.parquet"
SPLIT_PATH = "/home/orion/Work/thelpy/uni-ml-project/data/processed/split.parquet"
MODELS_DIR = "/home/orion/Work/thelpy/uni-ml-project/data/models"
split = sm.load_split(SPLIT_PATH)
exported = sm.export_app_models(pd.read_parquet(FEATURES), pd.read_parquet(FEATURES7), split, MODELS_DIR)
print("saved:", sm.save_report(exported, "step7_export"))
