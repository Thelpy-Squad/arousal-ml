"""Static guard: no cell may show rows.

The checker is row_output_problems in src/nb_tool.py. run() applies it to every cell before executing
it. This file applies it to the tagged code cells of pipeline/*.py: the runner only executes cells that
carry a tags=[...] marker, so untagged cells (old steps, templates) are not checked. It is tested on
inline snippets, so the rules hold even while pipeline/ has no twin yet. The checker is loaded from its
file path, so the test does not depend on how src/ is put on sys.path.
"""
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "nb_tool.py"
PIPELINE = ROOT / "pipeline"


def load_nb_tool():
    spec = importlib.util.spec_from_file_location("nb_tool", SRC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


nt = load_nb_tool()

GOOD = [
    pytest.param('print("rows checked")\nx = sm.load(1)\n', id="print-text"),
    pytest.param('print("n", sm.count_rows(df))\nx = sm.load(1)\n', id="print-sm-call"),
    pytest.param('sm.save_report(rep, "label_report")\n', id="last-sm-call"),
    pytest.param('sm.report.save(rep)\n', id="last-sm-two-level-call"),
    pytest.param('"done"\n', id="last-constant"),
    pytest.param('# %% [markdown]\n# df.head() and print(df)\n', id="markdown-cell-skipped"),
    pytest.param('print("done")\n', id="last-print-text"),
    pytest.param('print("n", sm.count_rows(df))\n', id="last-print-sm-call"),
    pytest.param('import os\nx = os.path.join("a", "b")\nsm.save_report(x, "r")\n', id="import-os-path"),
    pytest.param('# %%\nx = sm.load(1)\n# %%\nsm.save_report(x, "r")\n', id="two-good-cells"),
    pytest.param('# %% [markdown]\n# a note\n#\n# more text\n# %%\nx = sm.load(1)\n', id="markdown-comments-only"),
]

BAD = [
    pytest.param("x = df.head()\n", "row access .head", id="head"),
    pytest.param("x = df.iloc[0]\n", "row access .iloc", id="iloc"),
    pytest.param("x = df.values\n", "row access .values", id="values"),
    pytest.param("print(df)\n", "print()", id="print-frame"),
    pytest.param('print(f"n={n}")\n', "print()", id="print-fstring"),
    pytest.param('print("n", x)\n', "print()", id="print-name"),
    pytest.param('print("ok", sep=df)\n', "print()", id="print-keyword-value"),
    pytest.param("display(df)\n", "display()", id="display"),
    pytest.param("repr(df)\n", "repr()", id="repr"),
    pytest.param("pprint.pprint(x)\n", "pprint()", id="pprint-attribute"),
    pytest.param("df\n", "bare expression", id="last-name"),
    pytest.param("df.shape\n", "bare expression", id="last-attribute"),
    pytest.param("x = 1\nsm.count(df) + 1\n", "bare expression", id="last-binop"),
    pytest.param("x = df.to_json()\n", "row export .to_json", id="to-json"),
    pytest.param('df.to_csv("out.csv")\nsm.save_report(1, "r")\n', "row export .to_csv", id="to-csv"),
    pytest.param("x = df.to_parquet('p')\n", "row export .to_parquet", id="to-parquet"),
    pytest.param("x = df.to_excel('p')\n", "row export .to_excel", id="to-excel"),
    pytest.param("x = df.to_pickle('p')\n", "row export .to_pickle", id="to-pickle"),
    pytest.param("x = df.to_clipboard()\n", "row export .to_clipboard", id="to-clipboard"),
    pytest.param("x = df.to_records()\n", "row export .to_records", id="to-records"),
    pytest.param('f = open("x")\nsm.save_report(f, "r")\n', "call to open()", id="open"),
    pytest.param("s = str(x)\nsm.save_report(s, 'r')\n", "call to str()", id="str"),
    pytest.param("s = json.dumps(x)\nsm.save_report(s, 'r')\n", "call to json.dumps()", id="json-dumps"),
    pytest.param("json.dump(x, fh)\nsm.save_report(x, 'r')\n", "call to json.dump()", id="json-dump"),
    pytest.param('v = getattr(x, "head")\nsm.save_report(v, "r")\n', "call to getattr()", id="getattr"),
    pytest.param('exec("x = 1")\nsm.save_report(x, "r")\n', "call to exec()", id="exec"),
    pytest.param('v = eval("x")\nsm.save_report(v, "r")\n', "call to eval()", id="eval"),
    pytest.param('m = __import__("os")\nsm.save_report(m, "r")\n', "call to __import__()", id="import-dunder"),
    pytest.param("y = x[:5]\nsm.save_report(y, 'r')\n", "slice", id="slice-head"),
    pytest.param("y = x[1:]\nsm.save_report(y, 'r')\n", "slice", id="slice-tail"),
    pytest.param("y = x[::2]\nsm.save_report(y, 'r')\n", "slice", id="slice-step"),
    pytest.param("# %% [markdown]\ndf.head()\n", "markdown cell holds uncommented code", id="markdown-holds-code"),
    pytest.param("%matplotlib inline\nx = sm.load(1)\n", "magic or shell line", id="magic-line"),
    pytest.param("!pip install x\nx = sm.load(1)\n", "magic or shell line", id="shell-line"),
    pytest.param("if True:\n    %time x = sm.load(1)\n", "magic or shell line", id="indented-magic"),
    pytest.param('!ls\nsm.save_report(1, "r")\n', "magic or shell line", id="bang-escape"),
    pytest.param("import subprocess\nsm.save_report(1, 'r')\n", "shell call", id="import-subprocess"),
    pytest.param("import shutil\nsm.save_report(1, 'r')\n", "shell call", id="import-shutil"),
    pytest.param("import pty\nsm.save_report(1, 'r')\n", "shell call", id="import-pty"),
    pytest.param("from subprocess import run\nsm.save_report(1, 'r')\n", "shell call", id="from-subprocess"),
    pytest.param("from os import popen\nsm.save_report(1, 'r')\n", "shell call", id="from-os-popen"),
    pytest.param("import os as o\no.system('ls')\nsm.save_report(1, 'r')\n", "shell call", id="os-system-alias"),
    pytest.param("os.popen('ls')\nsm.save_report(1, 'r')\n", "shell call", id="os-popen"),
    pytest.param("subprocess.run(['ls'])\nsm.save_report(1, 'r')\n", "shell call", id="subprocess-run"),
    pytest.param("shutil.rmtree('x')\nsm.save_report(1, 'r')\n", "shell call", id="shutil-call"),
    pytest.param("system('ls')\nsm.save_report(1, 'r')\n", "shell call", id="bare-system"),
    pytest.param("popen('ls')\nsm.save_report(1, 'r')\n", "shell call", id="bare-popen"),
    pytest.param("# %%\nx = sm.load(1)\n# %% [markdown]\n%time df.head()\n",
                 "markdown cell holds uncommented code", id="markdown-holds-magic"),
]


@pytest.mark.parametrize("source", GOOD)
def test_checker_accepts_safe_cells(source):
    assert nt.row_output_problems(source) == []


@pytest.mark.parametrize("source, rule", BAD)
def test_checker_rejects_row_output(source, rule):
    problems = nt.row_output_problems(source)
    assert problems, "no violation reported"
    assert any(rule in problem for problem in problems), problems


def test_violation_names_the_cell_number():
    source = "# %%\nx = sm.load(1)\n# %%\ndf.head()\n"
    problems = nt.row_output_problems(source)
    assert "cell 2: row access .head" in problems
    assert all(problem.startswith("cell 2: ") for problem in problems)


def test_problems_never_contain_source_text():
    source = "x = df.head()  # SECRET_ROW_VALUE\nprint(f'{SECRET_ROW_VALUE}')\n"
    problems = nt.row_output_problems(source)
    assert problems
    assert not any("SECRET_ROW_VALUE" in problem or "df" in problem for problem in problems), problems


def test_unparseable_cell_is_refused_not_skipped():
    problems = nt.row_output_problems("def broken(:\n")
    assert problems == ["cell 0: cell does not parse, so it cannot be checked"]


TAGGED = re.compile(r"\btags=\[")


def percent_cells(text: str):
    """(marker line, body lines) per cell of a percent-format text. Cell 0 is the text before the first marker,
    with an empty marker, so the numbers match nb_tool's."""
    cells, marker, lines = [], "", []
    for line in text.splitlines():
        if line.startswith("# %%"):
            cells.append((marker, lines))
            marker, lines = line, []
        else:
            lines.append(line)
    cells.append((marker, lines))
    return cells


def tagged_code_cells(text: str):
    """(cell number, body) for each code cell whose # %% line carries a tags=[...] marker. Only these are checked:
    the runner executes only tagged cells, so untagged ones (old steps, templates) are left alone."""
    return [
        (number, "\n".join(lines))
        for number, (marker, lines) in enumerate(percent_cells(text))
        if TAGGED.search(marker) and not marker.startswith("# %% [markdown]")
    ]


def problems_in(text: str) -> list[str]:
    """Problems in the tagged code cells of a twin, each cell checked on its own, as run() checks a selected cell.
    Each body is one cell, so the checker numbers it 0; the number is replaced by the twin's cell number."""
    return [f"cell {number}: {problem.split(': ', 1)[1]}"
            for number, body in tagged_code_cells(text)
            for problem in nt.row_output_problems(body)]


def test_tagged_pipeline_cells_show_no_rows():
    # With no twin yet the folder has no .py files: the check passes.
    found = []
    for path in sorted(PIPELINE.glob("*.py")):
        found += [f"{path.name}: {problem}" for problem in problems_in(path.read_text())]
    assert not found, "\n".join(found)


def test_every_tagged_pipeline_cell_is_checked():
    # Second assertion: every tagged code marker in the file (raw lines, no cell splitting) is among the cells
    # checked above, so a parsing slip cannot skip a tagged cell. Each checked cell passes in the test above.
    for path in sorted(PIPELINE.glob("*.py")):
        text = path.read_text()
        markers = [line for line in text.splitlines()
                   if line.startswith("# %%") and TAGGED.search(line) and not line.startswith("# %% [markdown]")]
        assert len(tagged_code_cells(text)) == len(markers), path.name


def test_tagged_bad_cell_fails():
    problems = problems_in('# %% tags=["step4-split"]\ndf.head()\n')
    assert any(problem.startswith("cell 1: row access .head") for problem in problems), problems


def test_untagged_bad_cell_is_ignored():
    text = "# %%\ndf.head()\n"
    assert tagged_code_cells(text) == []
    assert problems_in(text) == []


def test_untagged_bad_cell_beside_a_tagged_good_one_is_ignored():
    text = '# %%\ndf.head()\n# %% tags=["step4"]\nx = sm.load(1)\n'
    assert problems_in(text) == []
    assert [number for number, _ in tagged_code_cells(text)] == [2]


def test_tagged_cell_numbering_counts_untagged_cells_before_it():
    text = '# %%\nx = sm.load(1)\n# %% tags=["step4"]\ndf.head()\n'
    assert "cell 2: row access .head" in problems_in(text)


def test_single_quoted_and_empty_tag_markers_count_as_tagged():
    assert problems_in("# %% tags=['step4']\ndf.head()\n")
    assert [number for number, _ in tagged_code_cells("# %% tags=[]\nx = sm.load(1)\n")] == [1]


def test_tag_marker_is_read_from_the_cell_line_only():
    # A tags=[ inside a code line is not a marker.
    assert tagged_code_cells('# %%\nx = {"tags=[": 1}\ndf.head()\n') == []


def test_tagged_markdown_cell_is_not_a_code_cell():
    assert tagged_code_cells('# %% [markdown] tags=["notes"]\n# df.head()\n') == []
