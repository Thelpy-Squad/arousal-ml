# Cells for the notebook, step 2: labels.
# Copy each block between "# %%" markers into its own notebook cell (in order, at the bottom).
# "# %% [markdown]" blocks go into Markdown cells: copy the text without the leading "# ".
# Do NOT run this file directly; it holds no results. Results live only in the notebook.

# %% [markdown]
# ## Step 2: Labels (self-reports)
#
# **Goal:** understand the labels before defining classes.
# - the scales of `arousal` and `valence`, and their neutral point
# - where the "neutral blob" sits on the valence–arousal plane (expected shift to positive valence)
# - how much people differ in their own rating style (global vs per-person centre)
# - the `intenseEmotion` categories and how they relate to arousal
# - timing: where the 5-minute sensor window sits relative to the self-report
#
# **Privacy:** `label_report` returns aggregates only. A value, bin, category or grid cell is
# shown only when it covers at least K = 10 rows and 10 distinct people. Free text, IDs, exact
# timestamps, min/max and the old model's probabilities are never reported.

# %% Setup (re-run after every change in src/safe_ml.py)
import sys, importlib
sys.path.insert(0, "/home/orion/Work/uni-ml-project/src")
import safe_ml as sm
importlib.reload(sm)
DATA_ROOT = "/run/media/orion/My Passport/LarField"
print("safe_ml loaded")

# %% Run the label report (3-6 min on USB; prints count-only progress)
rep_labels = sm.label_report(DATA_ROOT)
path = sm.save_report(rep_labels, "label_report")
print("saved:", path)

# %% Tables (if rep_labels is gone after a kernel restart, uncomment the next 2 lines)
# import json
# rep_labels = json.load(open("/home/orion/Work/uni-ml-project/reports/label_report.json"))
from IPython.display import display, Markdown
tables = sm.label_report_tables(rep_labels)
for name, table in tables.items():
    display(Markdown(f"**{name}**"))
    display(table)

# %% Charts
import matplotlib.pyplot as plt
for fig in sm.plot_label_report(rep_labels):
    plt.show()

# %% [markdown]
# ### Decisions (filled in after reading the results)
# **Findings (from reports/label_report.json):** both scales are 0–100 with midpoint 50;
# ~1 in 4 answers is exactly 50 (likely an untouched slider); positive shift (arousal median 55,
# valence 56); only ~15% of label variance is between people; intenseEmotion YES 42% / NO 47% /
# DONT_KNOW 11%; 28% of events were triggered by the old model (source = ML_MODEL, biased);
# the 5-minute window is centred on emotionTimestamp (−150 s … +150 s).
#
# - **Scales:** arousal and valence both 0–100, midpoint 50 (confirmed).
# - **Cut out the middle:** drop events with valence and arousal both in [40, 60]
#   (~5.3k of 17.5k, incl. the untouched-slider 50s), plus arousal == 50 exactly.
# - **Label (main):** high vs low arousal. Class 1 = arousal > 50, class 0 = arousal < 50.
#   Positive class for F1 = high arousal.
# - **Imbalance:** high arousal is the majority after the cut (~70/30 estimated), so we also
#   report balanced accuracy, macro F1 and PR-AUC.
# - **Evaluation in two variants:** (1) cut test set (main), (2) full test set with the middle
#   labelled by the 50 line (realistic for the app). Plus training with vs without the cut,
#   compared on validation.
# - **Window position:** centred on emotionTimestamp (−150 s … +150 s). The app detects with a
#   ~150 s delay.
# - **Bias:** 28% of events were triggered by the old model (source = ML_MODEL); results are
#   also reported on SCHEDULED events only.
