"""format_notebook on SYNTHETIC fixtures (fake cells, fake notebook JSON) in tmp_path. Nothing real is read."""
import fnmatch
import json
import stat
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import format_notebook as fn  # noqa: E402

SECRET = "SECRET_ROW_42"
SETUP = 'import sys\nsys.path.insert(0, "/fake/root/src")\nimport safe_ml as sm\nprint("safe_ml loaded")'
LABEL = 'rep_labels = sm.label_report(ROOT)\npath = sm.save_report(rep_labels, "label_report")\nprint("saved:", path)'
LABEL_STEP = ("# Run the label report\nrep_labels = sm.label_report(ROOT)\n"
              "# a comment that the notebook cell does not have\n"
              'path = sm.save_report(rep_labels, "label_report")\nprint("saved:", path)')
STEP_02 = """# Cells for the notebook, step 2: labels.
# header text that is dropped

# %% [markdown]
# ## Step 2: Labels
#
# Findings to read.

# %% Setup (re-run after every change)
import sys
sys.path.insert(0, "/fake/root/src")
import safe_ml as sm

# %% Run the label report
rep_labels = sm.label_report(ROOT)
# a comment that the notebook cell does not have
path = sm.save_report(rep_labels, "label_report")
print("saved:", path)

# %% [markdown]
# ### Findings
# More text.
"""
STEP_03 = """# Cells for the notebook, step 3: features.

# %% [markdown]
# ## Step 3: Features
#
# Feature text.

# %% Setup
import sys
sys.path.insert(0, "/fake/root/src")
import sensor_features, safe_ml as sm

# %% Build the table
feats = sensor_features.build(ROOT)
print(len(feats))
"""


def _cell(cell_type, source, cid, outputs=None):
    cell = {"cell_type": cell_type, "id": cid, "metadata": {}, "source": source.splitlines(keepends=True)}
    if cell_type == "code":
        cell["execution_count"] = 1 if outputs else None
        cell["outputs"] = outputs or []
    return cell


def _stream(text):
    return [{"name": "stdout", "output_type": "stream", "text": text.splitlines(keepends=True)}]


def _notebook():
    return {
        "cells": [
            _cell("markdown", "# Project\n\nIntro.", "title0"),
            _cell("markdown", "## 0. Configuration\nold", "tpl0"),
            _cell("code", SETUP, "setup1", _stream("safe_ml loaded\n")),
            _cell("markdown", "## 1. Load\nold", "tpl1"),
            _cell("code", LABEL, "label1", _stream(f"{SECRET} rows\nsaved: out\n")),
            _cell("code", "df = make_df(ROOT)\nprint(df.shape)", "tpl2", _stream("(1, 2)\n")),
            _cell("markdown", "## 6. Where the model runs (Wear OS or not)\n\nOn the phone.", "notes6"),
            _cell("markdown", "# 7 other cells\nold", "tpl7"),
            _cell("code", SETUP, "setup2", _stream("duplicate\n")),
            _cell("code", "rep = sm.event_structure_report(ROOT)", "event1", _stream("events ok\n")),
            _cell("code", "x = 1", "unknown1"),
        ],
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _steps():
    return [("02_labels.py", STEP_02), ("03_features.py", STEP_03)]


def _fixture(tmp_path, nbformat_minor=5):
    nb_path = tmp_path / "nb"
    nb = {**_notebook(), "nbformat_minor": nbformat_minor}
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    cells = tmp_path / "cells"
    cells.mkdir()
    (cells / "02_labels.py").write_text(STEP_02, encoding="utf-8")
    (cells / "03_features.py").write_text(STEP_03, encoding="utf-8")
    (cells / "README.txt").write_text("not a step file", encoding="utf-8")
    return nb_path, cells


def _src(cell):
    return "".join(cell["source"])


def _built():
    return fn.build_notebook(_notebook(), _steps())


def test_parse_percent_file_drops_header_and_prefixes():
    text = "# header\n\n# %% [markdown]\n# ## Title\n#\n# body\n\n# %% Setup\nx = 1\n\n# %%\ny = 2\n"
    assert fn.parse_percent_file(text) == [
        {"cell_type": "markdown", "source": "## Title\n\nbody", "title": None},
        {"cell_type": "code", "source": "# Setup\nx = 1", "title": "Setup"},
        {"cell_type": "code", "source": "y = 2", "title": None},
    ]


def test_parse_percent_file_skips_empty_cells():
    cells = fn.parse_percent_file("# %% [markdown]\n#\n\n# %%\n\n# %% [markdown]\n# kept\n")
    assert [c["source"] for c in cells] == ["kept"]


def test_normalize_code_and_setup_detection():
    assert fn.normalize_code("a = 1  \n\n# note\n   # indented note\nb = 2") == "a = 1\nb = 2"
    assert fn.is_setup_cell({"cell_type": "code", "source": SETUP})
    assert not fn.is_setup_cell({"cell_type": "markdown", "source": SETUP})
    step3_like = "import safe_ml as sm\nimport sensor_features\nsys.path.insert(0, 'x')"
    assert not fn.is_setup_cell({"cell_type": "code", "source": step3_like})


def test_order_origins_and_outputs():
    new_nb, plan = _built()
    assert [_src(c) for c in new_nb["cells"]] == [
        "# Project\n\nIntro.",
        SETUP,
        "## Step 1: Event structure (masked scan)",
        "rep = sm.event_structure_report(ROOT)",
        "## Step 2: Labels\n\nFindings to read.",
        LABEL_STEP,
        "### Findings\nMore text.",
        "## Step 3: Features\n\nFeature text.",
        "# Setup\nimport sys\nsys.path.insert(0, \"/fake/root/src\")\nimport sensor_features, safe_ml as sm",
        "# Build the table\nfeats = sensor_features.build(ROOT)\nprint(len(feats))",
        "## Notes: where the model runs (Wear OS or not)\n\nOn the phone.",
        "## Unsorted (review and move or delete)",
        "x = 1",
    ]
    assert [(p["type"], p["origin"], p["outputs"]) for p in plan] == [
        ("markdown", "notebook #0", 0),
        ("code", "notebook #2", 1),
        ("markdown", "generated", 0),
        ("code", "notebook #9", 1),
        ("markdown", "02_labels.py #0", 0),
        ("code", "02_labels.py #2", 1),
        ("markdown", "02_labels.py #3", 0),
        ("markdown", "03_features.py #0", 0),
        ("code", "03_features.py #1", 0),
        ("code", "03_features.py #2", 0),
        ("markdown", "notebook #6", 0),
        ("markdown", "generated", 0),
        ("code", "notebook #10", 0),
    ]
    label_cell = new_nb["cells"][5]
    assert label_cell["outputs"][0]["text"] == [f"{SECRET} rows\n", "saved: out\n"]


def test_no_template_cells_and_one_safe_ml_setup():
    new_nb, _ = _built()
    texts = [_src(c) for c in new_nb["cells"]]
    for banned in ("## 0. Configuration", "## 1. Load", "# 7 other cells", "make_df"):
        assert not any(banned in t for t in texts)
    assert not any(fn.is_template_cell(c) for c in new_nb["cells"])
    assert sum(fn.is_setup_cell(c) for c in new_nb["cells"]) == 1


def test_ids_unique_and_output_keys_by_type():
    new_nb, _ = _built()
    ids = [c["id"] for c in new_nb["cells"]]
    assert len(ids) == len(set(ids))
    for cell in new_nb["cells"]:
        if cell["cell_type"] == "code":
            assert "outputs" in cell and "execution_count" in cell
        else:
            assert "outputs" not in cell and "execution_count" not in cell


def test_summary_counts():
    _, plan = _built()
    summary = fn.plan_summary(_notebook(), plan)
    assert summary == {
        "cells_before": 11,
        "cells_after": 13,
        "reused_with_outputs": 1,
        "from_cells_files": 6,
        "generated": 2,
        "dropped_template": 4,
        "dropped_duplicate_setup": 2,
        "unsorted": 1,
    }


def test_dry_run_writes_nothing(tmp_path, capsys):
    nb_path, cells = _fixture(tmp_path)
    before = nb_path.read_bytes()
    assert fn.main([str(nb_path), "--cells-dir", str(cells), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert nb_path.read_bytes() == before
    assert list(tmp_path.glob("nb.bak-*")) == []
    assert "written:" not in out
    assert "README" not in out


def test_real_run_backs_up_and_prints_no_content(tmp_path, capsys):
    nb_path, cells = _fixture(tmp_path)
    original = nb_path.read_bytes()
    assert fn.main([str(nb_path), "--cells-dir", str(cells)]) == 0
    out = capsys.readouterr().out

    backups = list(tmp_path.glob("nb.bak-*"))
    assert len(backups) == 1 and backups[0].read_bytes() == original
    written = json.loads(nb_path.read_text(encoding="utf-8"))
    assert len(written["cells"]) == 13
    assert written["nbformat_minor"] == 5 and written["metadata"] == _notebook()["metadata"]
    for banned in (SECRET, "label_report(", "Where the model runs", "sensor_features", "rep_labels"):
        assert banned not in out
    assert "backup:" in out and "written:" in out


def test_second_run_is_idempotent(tmp_path):
    new_nb, _ = _built()
    again, _ = fn.build_notebook(new_nb, _steps())
    assert [(c["cell_type"], _src(c)) for c in again["cells"]] == \
        [(c["cell_type"], _src(c)) for c in new_nb["cells"]]
    assert [c.get("outputs") for c in again["cells"]] == [c.get("outputs") for c in new_nb["cells"]]
    sources = [_src(c) for c in again["cells"]]
    assert sources.count("## Step 1: Event structure (masked scan)") == 1
    assert sources.count("## Unsorted (review and move or delete)") == 1
    assert [s for s in sources if "where the model runs" in s.lower()] == [
        "## Notes: where the model runs (Wear OS or not)\n\nOn the phone."]


def test_main_rejects_missing_path_and_bad_notebook(tmp_path):
    assert fn.main([str(tmp_path / "missing"), "--cells-dir", str(tmp_path)]) == 1
    bad = tmp_path / "bad"
    bad.write_text('{"nbformat": 4}', encoding="utf-8")
    assert fn.main([str(bad), "--cells-dir", str(tmp_path)]) == 1
    assert list(tmp_path.glob("bad.bak-*")) == []


def _nb(cells):
    return {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}


def _step(text):
    return [("01_step.py", text)]


# Review item 1: a template cell is never the kept setup.
def test_template_setup_is_never_the_kept_setup():
    bad = 'import safe_ml as sm\nsys.path.insert(0, "/fake/root/src")\nSEED = 1'
    nb = _nb([_cell("code", bad, "bad1", _stream("bad\n")), _cell("code", SETUP, "good1", _stream("good\n"))])
    new_nb, plan = fn.build_notebook(nb, [])
    assert [c["id"] for c in new_nb["cells"]] == ["good1"]
    assert plan[0]["origin"] == "notebook #1"
    assert plan.drops["dropped_template"] == 1


# Review item 2: matching runs before the template check, and the regex ignores comments.
def test_template_looking_code_is_reused_before_the_template_check():
    tpl = _cell("code", "df = make_df(ROOT)\nprint(df.shape)", "tplA", _stream("shape\n"))
    new_nb, plan = fn.build_notebook(_nb([tpl]), _step("# %%\ndf = make_df(ROOT)\nprint(df.shape)\n"))
    assert [c["id"] for c in new_nb["cells"]] == ["tplA"]
    assert new_nb["cells"][0]["outputs"][0]["text"] == ["shape\n"]
    assert plan[0]["origin"] == "01_step.py #0"
    assert plan.drops["dropped_template"] == 0


def test_template_regex_ignores_comments_and_unmatched_cell_goes_to_unsorted():
    cmt = _cell("code", "# uses df later\nx = 2", "cmt1", _stream("two\n"))
    new_nb, plan = fn.build_notebook(_nb([cmt]), [])
    assert [_src(c) for c in new_nb["cells"]] == [
        "## Unsorted (review and move or delete)", "# uses df later\nx = 2"]
    assert new_nb["cells"][1]["outputs"][0]["text"] == ["two\n"]
    assert plan.drops["dropped_template"] == 0
    assert plan.drops["unsorted"] == 1


# Review item 3: a notebook setup is a duplicate only when identical to the kept setup or a step setup.
def test_setup_is_duplicate_only_when_identical_to_kept_setup():
    other = 'import safe_ml as sm\nsys.path.insert(0, "/fake/root/other")'
    nb = _nb([
        _cell("code", SETUP, "kept", _stream("kept\n")),
        _cell("code", SETUP + "\n# a note", "dupc", _stream("dup\n")),
        _cell("code", other, "diff", _stream("keep me\n")),
    ])
    new_nb, plan = fn.build_notebook(nb, [])
    assert [_src(c) for c in new_nb["cells"]] == [SETUP, "## Unsorted (review and move or delete)", other]
    assert new_nb["cells"][-1]["outputs"][0]["text"] == ["keep me\n"]
    assert plan.drops["dropped_duplicate_setup"] == 1
    assert plan.drops["unsorted"] == 1


def test_setup_equal_to_a_step_setup_is_dropped():
    other = 'import safe_ml as sm\nsys.path.insert(0, "/fake/root/other")'
    nb = _nb([_cell("code", SETUP, "kept", _stream("kept\n")), _cell("code", other, "dup2", _stream("dup\n"))])
    new_nb, plan = fn.build_notebook(nb, [("01_setup.py", "# %%\n" + other + "\n")])
    assert [c["id"] for c in new_nb["cells"]] == ["kept"]
    assert plan.drops["dropped_duplicate_setup"] == 2


# Review item 4: a notebook markdown cell with the same first line keeps its text.
def test_notebook_markdown_with_same_heading_keeps_its_text():
    nb = _nb([_cell("markdown", "## Step 2: Labels\n\nMy filled-in findings.", "md1")])
    steps = [("02_labels.py", "# %% [markdown]\n# ## Step 2: Labels\n#\n# Template findings.\n")]
    new_nb, plan = fn.build_notebook(nb, steps)
    assert [_src(c) for c in new_nb["cells"]] == ["## Step 2: Labels\n\nMy filled-in findings."]
    assert new_nb["cells"][0]["id"] == "md1"
    assert plan[0]["origin"] == "02_labels.py #0"
    again, _ = fn.build_notebook(new_nb, steps)
    assert [_src(c) for c in again["cells"]] == [_src(c) for c in new_nb["cells"]]


def test_exact_markdown_copy_is_preferred_over_an_earlier_heading_match():
    exact = "## Step 2: Labels\n\nFindings to read."
    nb = _nb([_cell("markdown", "## Step 2: Labels\n\nfilled A", "mdA"), _cell("markdown", exact, "mdB")])
    steps = [("02_labels.py", "# %% [markdown]\n# ## Step 2: Labels\n#\n# Findings to read.\n")]
    new_nb, _ = fn.build_notebook(nb, steps)
    assert [_src(c) for c in new_nb["cells"]] == [exact, "## Unsorted (review and move or delete)",
                                                  "## Step 2: Labels\n\nfilled A"]
    assert new_nb["cells"][0]["id"] == "mdB"


def test_first_heading_match_wins_when_no_exact_copy():
    nb = _nb([_cell("markdown", "## Step 2: Labels\n\nfilled A", "mdA"),
              _cell("markdown", "## Step 2: Labels\n\nfilled B", "mdB")])
    steps = [("02_labels.py", "# %% [markdown]\n# ## Step 2: Labels\n#\n# Findings to read.\n")]
    new_nb, _ = fn.build_notebook(nb, steps)
    assert new_nb["cells"][0]["id"] == "mdA"
    assert _src(new_nb["cells"][-1]) == "## Step 2: Labels\n\nfilled B"


# Review item 5: comment-only step cells match only an exactly equal notebook cell, and stay stable.
def test_comment_only_step_cell_is_stable_across_runs():
    steps = [("01_notes.py", "# %% Notes\n# just a comment\n# more\n")]
    first, _ = fn.build_notebook(_nb([_cell("markdown", "# Title", "t1")]), steps)
    assert [_src(c) for c in first["cells"]] == ["# Title", "# Notes\n# just a comment\n# more"]
    assert first["cells"][1]["outputs"] == []
    second, _ = fn.build_notebook(first, steps)
    third, _ = fn.build_notebook(second, steps)
    assert len(second["cells"]) == len(third["cells"]) == 2
    assert [_src(c) for c in third["cells"]] == [_src(c) for c in first["cells"]]


def test_comment_only_step_cell_reuses_only_an_exact_match():
    steps = [("01_notes.py", "# %% Notes\n# just a comment\n# more\n")]
    nb = _nb([_cell("code", "# Notes\n# just a comment\n# more", "cm1", _stream("kept\n")),
              _cell("code", "# something else", "cm2", _stream("other\n"))])
    new_nb, plan = fn.build_notebook(nb, steps)
    assert [c["id"] for c in new_nb["cells"]][0] == "cm1"
    assert new_nb["cells"][0]["outputs"][0]["text"] == ["kept\n"]
    assert _src(new_nb["cells"][-1]) == "# something else"
    assert plan.drops["unsorted"] == 1


# Review item 6: the backup pattern is ignored by git.
def test_backup_name_matches_the_gitignore_pattern(tmp_path):
    gitignore = Path(__file__).resolve().parent.parent / ".gitignore"
    patterns = [line.strip() for line in gitignore.read_text(encoding="utf-8").splitlines()]
    assert "*.bak-*" in patterns
    nb_path, cells = _fixture(tmp_path)
    assert fn.main([str(nb_path), "--cells-dir", str(cells)]) == 0
    backups = list(tmp_path.glob("nb.bak-*"))
    assert len(backups) == 1
    assert fnmatch.fnmatch(backups[0].name, "*.bak-*")


# Review item 7: nbformat_minor is at least 5, and the write is atomic.
@pytest.mark.parametrize("before, after", [(2, 5), (4, 5), (6, 6)])
def test_written_nbformat_minor_is_at_least_5(tmp_path, before, after):
    nb_path, cells = _fixture(tmp_path, nbformat_minor=before)
    assert fn.main([str(nb_path), "--cells-dir", str(cells)]) == 0
    assert json.loads(nb_path.read_text(encoding="utf-8"))["nbformat_minor"] == after


def test_written_file_keeps_its_mode_and_leaves_no_temp_file(tmp_path):
    nb_path, cells = _fixture(tmp_path)
    nb_path.chmod(0o640)
    assert fn.main([str(nb_path), "--cells-dir", str(cells)]) == 0
    assert stat.S_IMODE(nb_path.stat().st_mode) == 0o640
    assert list(tmp_path.glob("nb.*.tmp")) == []


def test_failed_write_leaves_the_original_notebook_intact(tmp_path, monkeypatch):
    nb_path, cells = _fixture(tmp_path)
    original = nb_path.read_bytes()

    def boom(*args, **kwargs):
        raise OSError("disk full (simulated)")

    monkeypatch.setattr(fn.json, "dump", boom)
    with pytest.raises(OSError):
        fn.main([str(nb_path), "--cells-dir", str(cells)])
    assert nb_path.read_bytes() == original
    assert list(tmp_path.glob("nb.*.tmp")) == []
