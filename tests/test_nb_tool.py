"""nb_tool on SYNTHETIC notebooks (nbformat.v4) in tmp_path, kernel python3.

Nothing under data/, notebooks/ or the external drive is read: every path is under tmp_path.
The run tests start a real headless kernel. They fail loudly when no python3 kernel exists.
"""
import ast
import json
import subprocess
import sys
from pathlib import Path

import nbformat
import pytest
from nbclient.exceptions import CellTimeoutError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import nb_tool as nt  # noqa: E402

SRC = Path(__file__).resolve().parent.parent / "src" / "nb_tool.py"
SECRET = "SECRET_VALUE_123"
CHANGED_LINE = "conflict: notebook or twin changed during the run; outputs not saved\n"


@pytest.fixture
def project(tmp_path):
    (tmp_path / "notebooks").mkdir()
    (tmp_path / "pipeline").mkdir()
    return tmp_path


def paths(root):
    return root / nt.NOTEBOOK, root / nt.TWIN, root / nt.STATE


def cell(source, tags=(), outputs=None, count=None):
    code = nbformat.v4.new_code_cell(source, metadata={"tags": list(tags)} if tags else {})
    if outputs is not None:
        code.outputs = outputs
    if count is not None:
        code.execution_count = count
    return code


def text_output(text):
    return nbformat.v4.new_output("stream", name="stdout", text=text)


def make_notebook(root, cells, kernel="python3"):
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": kernel, "display_name": "Python 3", "language": "python"}
    nb.cells = cells
    nb_path, _, _ = paths(root)
    nbformat.write(nb, str(nb_path))
    return nb_path


def read_cells(root):
    return nbformat.read(str(paths(root)[0]), as_version=4).cells


def edit_notebook_source(root, index, source):
    nb_path = paths(root)[0]
    nb = nbformat.read(str(nb_path), as_version=4)
    nb.cells[index].source = source
    nbformat.write(nb, str(nb_path))


def run_tags(root, tags, **kwargs):
    nb_path, twin, state = paths(root)
    return nt.run(nb_path, twin, state, tags, **kwargs)


def snapshot(root):
    return [path.read_bytes() for path in paths(root)[:2]]


def test_input_hash_ignores_outputs_and_counts():
    plain = nbformat.v4.new_notebook(cells=[cell("x = 1", ["step4"])])
    done = nbformat.v4.new_notebook(cells=[cell("x = 1", ["step4"], [text_output("hi\n")], 7)])
    assert nt.input_hash(plain) == nt.input_hash(done)


def test_input_hash_changes_with_source_and_tags():
    base = nbformat.v4.new_notebook(cells=[cell("x = 1", ["step4"])])
    edited = nbformat.v4.new_notebook(cells=[cell("x = 2", ["step4"])])
    retagged = nbformat.v4.new_notebook(cells=[cell("x = 1", ["setup"])])
    assert len({nt.input_hash(nb) for nb in (base, edited, retagged)}) == 3


def test_input_hash_does_not_depend_on_tag_order():
    ab = nbformat.v4.new_notebook(cells=[cell("x = 1", ["a", "b"])])
    ba = nbformat.v4.new_notebook(cells=[cell("x = 1", ["b", "a"])])
    assert nt.input_hash(ab) == nt.input_hash(ba)


def test_sync_creates_twin_then_reports_in_sync(project):
    make_notebook(project, [cell("x = 1", ["step4"])])
    nb_path, twin, state = paths(project)
    assert nt.sync(nb_path, twin, state) == "created py"
    assert twin.exists() and state.exists()
    assert nt.sync(nb_path, twin, state) == "in sync"


def test_twin_edit_keeps_outputs_of_unchanged_cells_and_drops_edited_ones(project):
    make_notebook(project, [
        cell("a = 1", outputs=[text_output("A-OLD\n")], count=1),
        cell("b = 2", outputs=[text_output("B-OLD\n")], count=2),
    ])
    nb_path, twin, state = paths(project)
    nt.sync(nb_path, twin, state)
    twin.write_text(twin.read_text().replace("b = 2", "b = 3"))
    assert nt.sync(nb_path, twin, state) == "py -> ipynb"
    cells = read_cells(project)
    assert cells[0].source == "a = 1"
    assert cells[0].outputs[0].text == "A-OLD\n"
    assert cells[1].source == "b = 3"
    assert cells[1].outputs == []
    assert nt.sync(nb_path, twin, state) == "in sync"


def test_notebook_edit_rewrites_the_twin(project):
    make_notebook(project, [cell("a = 1")])
    nb_path, twin, state = paths(project)
    nt.sync(nb_path, twin, state)
    edit_notebook_source(project, 0, "a = 5")
    assert nt.sync(nb_path, twin, state) == "ipynb -> py"
    assert "a = 5" in twin.read_text()
    assert nt.sync(nb_path, twin, state) == "in sync"


def test_both_changed_is_a_conflict_and_writes_nothing(project):
    make_notebook(project, [cell("a = 1")])
    nb_path, twin, state = paths(project)
    nt.sync(nb_path, twin, state)
    twin.write_text(twin.read_text().replace("a = 1", "a = 2"))
    edit_notebook_source(project, 0, "a = 3")
    before = snapshot(project)
    with pytest.raises(nt.SyncConflict):
        nt.sync(nb_path, twin, state)
    assert snapshot(project) == before


def test_no_state_and_different_sides_is_a_conflict_and_writes_nothing(project):
    make_notebook(project, [cell("a = 1")])
    nb_path, twin, state = paths(project)
    nt.sync(nb_path, twin, state)
    state.unlink()
    twin.write_text(twin.read_text().replace("a = 1", "a = 2"))
    before = snapshot(project)
    with pytest.raises(nt.SyncConflict):
        nt.sync(nb_path, twin, state)
    assert snapshot(project) == before


def test_hashes_that_differ_with_nothing_changed_since_the_last_sync_raise(project):
    make_notebook(project, [cell("a = 1")])
    nb_path, twin, state = paths(project)
    nt.sync(nb_path, twin, state)
    twin.write_text(twin.read_text().replace("a = 1", "a = 2"))
    # Record the current hashes as the baseline, so neither side looks changed.
    nt.record(state, nt.input_hash(nt.read_notebook(nb_path)), nt.input_hash(nt.read_twin(twin)))
    before = snapshot(project)
    with pytest.raises(nt.SyncConflict):
        nt.sync(nb_path, twin, state)
    assert snapshot(project) == before


def test_record_stores_what_is_on_disk_after_a_twin_edit(project):
    make_notebook(project, [cell("a = 1")])
    nb_path, twin, state = paths(project)
    nt.sync(nb_path, twin, state)
    twin.write_text(twin.read_text().replace("a = 1", "a = 2"))
    assert nt.sync(nb_path, twin, state) == "py -> ipynb"
    recorded = json.loads(state.read_text())
    assert recorded == {
        "ipynb": nt.input_hash(nt.read_notebook(nb_path)),
        "py": nt.input_hash(nt.read_twin(twin)),
    }


def test_outputs_of_a_changed_cell_are_not_taken_from_another_cell(project):
    make_notebook(project, [
        cell("report(x)", outputs=[text_output("O1\n")], count=1),
        cell("y = 1"),
        cell("report(y)", outputs=[text_output("O3\n")], count=3),
    ])
    nb_path, twin, state = paths(project)
    nt.sync(nb_path, twin, state)
    twin.write_text(twin.read_text().replace("report(y)", "report(x)"))
    assert nt.sync(nb_path, twin, state) == "py -> ipynb"
    cells = read_cells(project)
    assert cells[0].outputs[0].text == "O1\n"
    assert cells[2].source == "report(x)"
    assert cells[2].outputs == [] and cells[2].execution_count is None


def test_trailing_newline_is_normalised_and_outputs_kept(project):
    make_notebook(project, [cell("x = 1\n", outputs=[text_output("ONE\n")], count=1)])
    nb_path, twin, state = paths(project)
    assert nt.sync(nb_path, twin, state) == "created py"
    cells = read_cells(project)
    assert cells[0].source == "x = 1"
    assert cells[0].outputs[0].text == "ONE\n"
    assert nt.sync(nb_path, twin, state) == "in sync"


def test_twin_edit_that_adds_tags_converges(project):
    make_notebook(project, [cell("a = 1")])
    nb_path, twin, state = paths(project)
    nt.sync(nb_path, twin, state)
    tagged = twin.read_text().replace("# %%\na = 1", '# %% tags=["step4"]\na = 1')
    assert 'tags=["step4"]' in tagged
    twin.write_text(tagged)
    assert nt.sync(nb_path, twin, state) == "py -> ipynb"
    assert read_cells(project)[0].metadata.tags == ["step4"]
    assert nt.sync(nb_path, twin, state) == "in sync"


def test_run_executes_only_tagged_cells_and_writes_outputs_back_in_place(project, capfd):
    make_notebook(project, [
        cell("print('A-OUT')", ["step4"]),
        cell("print('B-OUT')", outputs=[text_output("B-KEEP\n")], count=9),
        cell("c = 3", ["step4"]),
        cell("print('D-OUT')", ["setup"]),
    ])
    assert run_tags(project, ["step4"]) == 0
    out, err = capfd.readouterr()
    assert out.startswith("ok: ran 2 cells (tags: step4) in ") and out.endswith("s\n")
    cells = read_cells(project)
    assert cells[0].outputs[0].text == "A-OUT\n"
    assert cells[1].outputs[0].text == "B-KEEP\n" and cells[1].execution_count == 9
    assert cells[2].execution_count is not None
    assert cells[3].outputs == [] and cells[3].execution_count is None


def test_failing_cell_reports_index_and_error_name_only(project, capfd):
    make_notebook(project, [
        cell("x = 1", ["step4"]),
        cell(f"raise KeyError({SECRET!r})", ["step4"]),
    ])
    assert run_tags(project, ["step4"]) == 1
    out, err = capfd.readouterr()
    assert out == "failed: notebook cell 1 (tags: step4), error KeyError\n"
    assert SECRET not in out + err


def test_raises_exception_tag_does_not_hide_an_error(project, capfd):
    make_notebook(project, [cell(f"raise KeyError({SECRET!r})", ["step4", "raises-exception"])])
    assert run_tags(project, ["step4"]) == 1
    out, err = capfd.readouterr()
    assert out == "failed: notebook cell 0 (tags: step4,raises-exception), error KeyError\n"
    assert SECRET not in out + err


def test_dynamic_exception_name_is_not_printed(project, capfd):
    make_notebook(project, [cell("raise type('SECRET 123!', (Exception,), {})('boom')", ["step4"])])
    assert run_tags(project, ["step4"]) == 1
    out, err = capfd.readouterr()
    assert out == "failed: notebook cell 0 (tags: step4), error error\n"
    assert "SECRET" not in out + err


def test_odd_tag_names_are_printed_as_question_marks(project, capfd):
    make_notebook(project, [cell("x = 1", ["SECRET 123!"])])
    assert run_tags(project, ["SECRET 123!"]) == 0
    out, err = capfd.readouterr()
    assert out.startswith("ok: ran 1 cells (tags: ?) in ")
    assert "SECRET" not in out + err


def test_printed_value_never_reaches_the_tool_output(project, capfd):
    make_notebook(project, [cell(f"print({SECRET!r})", ["step4"])])
    assert run_tags(project, ["step4"]) == 0
    out, err = capfd.readouterr()
    assert out.startswith("ok: ran 1 cells (tags: step4) in ")
    assert SECRET not in out + err
    assert SECRET in read_cells(project)[0].outputs[0].text


def test_timeout_names_the_cell_and_never_the_cell_source(project, capfd):
    make_notebook(project, [
        cell("x = 1", ["step4"]),
        cell("import time\ntime.sleep(30)  # SECRET_SLEEP\nNone", ["step4"]),
    ])
    assert run_tags(project, ["step4"], timeout=2) == 1
    out, err = capfd.readouterr()
    assert out == "failed: timeout in notebook cell 1\n"
    assert "SECRET_SLEEP" not in out + err


def test_timeout_before_any_cell_started_is_reported_without_an_index(project, monkeypatch, capsys):
    make_notebook(project, [cell("x = 1", ["step4"])])

    def never_started(nb, picked, notebook, timeout):
        scratch = nbformat.v4.new_notebook(cells=[nt.scratch_cell(nb.cells[i]) for i in picked])
        return scratch, CellTimeoutError("kernel did not start")

    monkeypatch.setattr(nt, "execute", never_started)
    assert run_tags(project, ["step4"]) == 1
    assert capsys.readouterr().out == "failed: timeout\n"


def test_error_output_fails_the_run_even_when_nbclient_did_not_raise(project, monkeypatch, capsys):
    make_notebook(project, [cell("x = 1", ["step4"])])

    def silent_error(nb, picked, notebook, timeout):
        scratch = nbformat.v4.new_notebook(cells=[nt.scratch_cell(nb.cells[i]) for i in picked])
        scratch.cells[0].execution_count = 1
        scratch.cells[0].outputs = [nbformat.v4.new_output("error", ename="KeyError", evalue="x", traceback=[])]
        return scratch, None

    monkeypatch.setattr(nt, "execute", silent_error)
    assert run_tags(project, ["step4"]) == 1
    assert capsys.readouterr().out == "failed: notebook cell 0 (tags: step4), error KeyError\n"


def test_drive_cell_is_refused_without_allow_drive(project, capsys):
    make_notebook(project, [cell('path = "/run/media/x"', ["step4"])])
    assert run_tags(project, ["step4"]) == 5
    assert capsys.readouterr().out == "refused: cell 0 reads the external drive (run it in VS Code)\n"
    assert run_tags(project, ["step4"], allow_drive=True) == 0


def test_cli_allow_drive_runs_the_drive_cell_with_one_status_line(project, capsys):
    make_notebook(project, [cell('path = "/run/media/x"', ["step4"])])
    assert nt.main(["--root", str(project), "run", "--tags", "step4"]) == 5
    capsys.readouterr()
    assert nt.main(["--root", str(project), "run", "--tags", "step4", "--allow-drive"]) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and out.startswith("ok:")


def test_cell_that_would_show_rows_is_refused_before_it_runs(project, capsys):
    make_notebook(project, [cell("x = 1", ["step4"]), cell("df.head()", ["step4"])])
    assert run_tags(project, ["step4"]) == 6
    out = capsys.readouterr().out
    assert out == "refused: notebook cell 1 breaks the no-rows rule (row access .head)\n"
    assert "df.head()" not in out
    cells = read_cells(project)
    assert all(c.outputs == [] and c.execution_count is None for c in cells)


@pytest.mark.parametrize("skip_tag", ["skip-execution", "skip-this-cell"])
def test_selected_cell_with_a_skip_tag_still_runs(project, capfd, skip_tag):
    make_notebook(project, [cell("print('SKIPPED-CELL')", ["step4", skip_tag])])
    assert run_tags(project, ["step4"]) == 0
    out, _ = capfd.readouterr()
    assert out.startswith("ok: ran 1 cells (tags: step4) in ")
    cells = read_cells(project)
    assert cells[0].outputs[0].text == "SKIPPED-CELL\n"
    assert cells[0].execution_count is not None


def test_empty_selected_cell_does_not_count_as_unrun(project, capsys):
    make_notebook(project, [cell("", ["step4"]), cell("x = 1", ["step4"])])
    assert run_tags(project, ["step4"]) == 0
    assert capsys.readouterr().out.startswith("ok: ran 2 cells (tags: step4) in ")


def test_selected_cell_that_did_not_run_fails_the_run(project, monkeypatch, capsys):
    make_notebook(project, [cell("x = 1", ["step4"])])

    def nothing_ran(nb, picked, notebook, timeout):
        scratch = nbformat.v4.new_notebook(cells=[nt.scratch_cell(nb.cells[i]) for i in picked])
        return scratch, None

    monkeypatch.setattr(nt, "execute", nothing_ran)
    assert run_tags(project, ["step4"]) == 1
    assert capsys.readouterr().out == "failed: notebook cell 0 (tags: step4) did not run\n"


@pytest.mark.parametrize("source", ["!ls", "import subprocess\nNone", "%time x = 1"])
def test_magic_or_shell_cell_is_refused_before_it_runs(project, capsys, source):
    make_notebook(project, [cell("x = 1", ["step4"]), cell(source, ["step4"])])
    assert run_tags(project, ["step4"]) == 6
    out = capsys.readouterr().out
    assert out.startswith("refused: notebook cell 1 breaks the no-rows rule (")
    assert source.split("\n")[0] not in out
    assert all(c.execution_count is None for c in read_cells(project))


def test_no_cell_with_the_tags_returns_4(project, capsys):
    make_notebook(project, [cell("x = 1", ["setup"])])
    assert run_tags(project, ["step4"]) == 4
    assert capsys.readouterr().out == "no cells with tags step4\n"


def test_run_stops_at_a_conflict_with_code_3(project, capsys):
    make_notebook(project, [cell("a = 1", ["step4"])])
    nb_path, twin, state = paths(project)
    nt.sync(nb_path, twin, state)
    twin.write_text(twin.read_text().replace("a = 1", "a = 2"))
    edit_notebook_source(project, 0, "a = 3")
    assert run_tags(project, ["step4"]) == 3
    assert capsys.readouterr().out == "conflict: notebook and pipeline twin both changed; Maciej must resolve\n"


def test_twin_change_during_the_run_writes_nothing(project, monkeypatch, capsys):
    make_notebook(project, [cell("a = 1", ["step4"])])
    nb_path, twin, state = paths(project)
    nt.sync(nb_path, twin, state)
    before = nb_path.read_bytes()
    real_execute = nt.execute

    def edit_twin_while_running(nb, picked, notebook, timeout):
        result = real_execute(nb, picked, notebook, timeout)
        twin.write_text(twin.read_text().replace("a = 1", "a = 2"))
        return result

    monkeypatch.setattr(nt, "execute", edit_twin_while_running)
    assert run_tags(project, ["step4"]) == 3
    assert capsys.readouterr().out == CHANGED_LINE
    assert nb_path.read_bytes() == before


def test_notebook_change_during_the_run_writes_nothing(project, monkeypatch, capsys):
    make_notebook(project, [cell("a = 1", ["step4"])])
    nb_path, twin, state = paths(project)
    nt.sync(nb_path, twin, state)
    real_execute = nt.execute

    def edit_notebook_while_running(nb, picked, notebook, timeout):
        result = real_execute(nb, picked, notebook, timeout)
        edit_notebook_source(project, 0, "a = 5")
        return result

    monkeypatch.setattr(nt, "execute", edit_notebook_while_running)
    assert run_tags(project, ["step4"]) == 3
    assert capsys.readouterr().out == CHANGED_LINE
    cells = read_cells(project)
    assert cells[0].source == "a = 5" and cells[0].outputs == [] and cells[0].execution_count is None


def test_missing_notebook_kernel_falls_back_to_python3(project, capfd):
    make_notebook(project, [cell("x = 1", ["step4"])], kernel="no-such-kernel")
    assert run_tags(project, ["step4"]) == 0
    assert capfd.readouterr().out.startswith("ok: ran 1 cells (tags: step4) in ")


@pytest.mark.parametrize("tags", ["Step4", "a;b", "x,", ""])
def test_cli_rejects_bad_tags_with_64_before_touching_anything(project, capsys, tags):
    assert nt.main(["--root", str(project), "run", "--tags", tags]) == 64
    assert capsys.readouterr().out == "bad tags: use comma-separated names of [a-z0-9_-]\n"
    assert not paths(project)[1].exists()


def test_cli_sync_prints_the_direction(project, capsys):
    make_notebook(project, [cell("x = 1")])
    assert nt.main(["--root", str(project), "sync"]) == 0
    assert capsys.readouterr().out == "sync: created py\n"


def test_cli_runs_isolated_and_exits_with_the_status_code(project):
    make_notebook(project, [cell("x = 1")])
    proc = subprocess.run(
        [sys.executable, "-I", str(SRC), "--root", str(project), "sync"],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "sync: created py\n"


def test_imports_no_local_project_module():
    allowed = set(sys.stdlib_module_names) | {"jupytext", "nbformat", "nbclient"}
    names = set()
    for node in ast.walk(ast.parse(SRC.read_text())):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import in nb_tool.py"
            names.add(node.module.split(".")[0])
    assert names <= allowed, sorted(names - allowed)
