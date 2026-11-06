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
# - Arousal scale and neutral point: 0–100, midpoint 50 (confirmed)
# - Centre: scale midpoint / global median / per-person median: _TBD_
# - Label A threshold (|arousal − centre| > t): _TBD_
# - Label B boundary shape (circle / square) and threshold: _TBD_
# - Window position relative to the self-report: _TBD_
