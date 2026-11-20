"""Keep the pipeline notebook and its code-only twin in step, and run tagged cells headless.

The notebook is notebooks/01_privacy_safe_pipeline.ipynb. Claude edits the twin,
pipeline/01_privacy_safe_pipeline.py (jupytext percent format, never outputs). This tool copies
the twin's code into the notebook, keeps the outputs of unchanged cells, and runs only the cells
that carry one of the given tags. Its only output is one status line: it never prints a cell's
source, an output, an exception message or a traceback. Library logging and stdout/stderr are
silenced while jupytext and nbclient run. Before a cell runs, a static check refuses code that
would show rows (row_output_problems).

  uv run python -I src/nb_tool.py sync
  uv run python -I src/nb_tool.py run --tags setup,step4 [--timeout N] [--allow-drive]

-I keeps this file's directory and the environment out of sys.path, so nothing next to the
script can shadow a library.

Exit codes: sync 0, or 3 on conflict. run: 0 ok, 1 cell failed or timed out, 2 other error,
3 conflict, 4 no cell with those tags, 5 refused (external drive), 6 refused (a cell breaks the
no-rows rule), 64 bad tags.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import jupytext
import nbclient
import nbformat
from jupytext.combine import combine_inputs_with_outputs, map_outputs_to_inputs
from nbclient.exceptions import CellTimeoutError

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = Path("notebooks/01_privacy_safe_pipeline.ipynb")  # relative to the project root
TWIN = Path("pipeline/01_privacy_safe_pipeline.py")
STATE = Path("pipeline/.sync_state.json")
CONFLICT = "conflict: notebook and pipeline twin both changed; Maciej must resolve"
CHANGED = "conflict: notebook or twin changed during the run; outputs not saved"
DRIVE_MARKERS = ("/run/media", "/media/", "/mnt/", "LarField", "My Passport")
TAG = re.compile(r"[a-z0-9_-]+")
SHOWN_TAG = re.compile(r"[a-z0-9_-]{1,32}")
SHOWN_ENAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{0,63}")
DEFAULT_KERNEL = "python3"
LOGGERS = ("", "traitlets", "nbclient")
NO_STOP_TAG = "raises-exception"  # nbclient would pass over this cell's error; removed before running
SKIP_PREFIX = "skip"  # nbclient skips a cell tagged skip-execution; any tag starting so is removed before running

# The no-rows rule (Maciej's decision, 2026-11-17): a cell may not show records, so these names are refused.
ROW_ATTRS = {
    "head", "tail", "sample", "to_string", "to_markdown", "to_html", "to_dict", "to_list",
    "tolist", "to_numpy", "values", "unique", "value_counts", "describe", "nlargest", "nsmallest",
    "iloc", "loc", "at", "iat",
}
EXPORT_ATTRS = {"to_json", "to_csv", "to_parquet", "to_excel", "to_pickle", "to_clipboard", "to_records"}
SHOW_CALLS = {"display", "repr", "pprint", "print"}
BANNED_CALLS = {"open", "str", "getattr", "exec", "eval", "__import__"}
BANNED_DOTTED = {("json", "dump"), ("json", "dumps")}
MARKDOWN_CODE = "markdown cell holds uncommented code"
MAGIC_LINE = "magic or shell line"
SHELL_CALL = "shell call"
SHELL_MODULES = {"subprocess", "shutil", "pty"}
SHELL_NAMES = {"system", "popen"}  # os.system, os.popen, or a bare call to either


class SyncConflict(Exception):
    """Both sides changed since the last sync, or they differ with nothing changed, or there is no state
    and they differ. Nothing is written."""


def source_of(cell) -> str:
    return "".join(cell.source) if isinstance(cell.source, list) else cell.source


def tags_of(cell) -> list[str]:
    return cell.get("metadata", {}).get("tags", [])


def input_hash(nb) -> str:
    """Hash of cell types, sources and sorted tags, in order. Outputs, counts and ids are ignored."""
    digest = hashlib.sha256()
    for cell in nb.cells:
        digest.update(json.dumps([cell.cell_type, source_of(cell), sorted(tags_of(cell))]).encode())
    return digest.hexdigest()


def shown_tags(tags) -> str:
    """Tags as they may be printed: each one that matches SHOWN_TAG, otherwise '?'."""
    return ",".join(tag if isinstance(tag, str) and SHOWN_TAG.fullmatch(tag) else "?" for tag in tags)


def shown_ename(ename) -> str:
    """An exception class name as it may be printed, otherwise 'error'."""
    return ename if isinstance(ename, str) and SHOWN_ENAME.fullmatch(ename) else "error"


@contextlib.contextmanager
def quiet():
    """Nothing the libraries print or log leaves the process: fds 1 and 2 go to os.devnull."""
    loggers = [logging.getLogger(name) for name in LOGGERS]
    levels = [logger.level for logger in loggers]
    sys.stdout.flush()  # text printed before this block must reach the real stdout, not the sink
    sys.stderr.flush()
    saved_fds = {fd: os.dup(fd) for fd in (1, 2)}
    saved_stderr = sys.stderr
    with open(os.devnull, "w") as sink:
        try:
            for logger in loggers:
                logger.setLevel(logging.CRITICAL)
            sys.stderr = sink
            for fd in (1, 2):
                os.dup2(sink.fileno(), fd)
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            for fd in (1, 2):
                os.dup2(saved_fds[fd], fd)
                os.close(saved_fds[fd])
            sys.stderr = saved_stderr
            for logger, level in zip(loggers, levels):
                logger.setLevel(level)


def read_notebook(path: Path):
    return nbformat.read(str(path), as_version=4)


def read_twin(path: Path):
    return jupytext.read(str(path), fmt="py:percent")


def write_atomic(path: Path, text: str) -> None:
    """Write beside path, then rename over it: a reader sees the old file or the new one, never half of one."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        if path.exists():
            shutil.copymode(path, tmp)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def save_notebook(nb, notebook: Path):
    """Write the notebook. Returns what was written, read back: its hash is what the next sync must find."""
    text = nbformat.writes(nb)
    write_atomic(notebook, text)
    return nbformat.reads(text, as_version=4)


def save_twin(nb, twin: Path):
    """Write the twin. Returns what was written, parsed back the way the next sync will read it."""
    text = jupytext.writes(nb, fmt="py:percent")
    write_atomic(twin, text)
    return jupytext.reads(text, fmt="py:percent")


def record(state: Path, h_nb: str, h_py: str) -> None:
    """Store the hashes of exactly what was written or read in this call."""
    write_atomic(state, json.dumps({"ipynb": h_nb, "py": h_py}) + "\n")


def read_stamped(notebook: Path, twin: Path):
    """The notebook as read, and a stamp of both files: the notebook's mtime and both input hashes."""
    mtime = notebook.stat().st_mtime_ns
    nb = read_notebook(notebook)
    return nb, (mtime, input_hash(nb), input_hash(read_twin(twin)))


def keep_matching_outputs(combined, source, old) -> None:
    """Outputs go only to the cell they were made from. jupytext copies outputs from the old cell it matched
    by content: keep them only when that old cell has the same source as the new one. Trailing whitespace
    does not count, because jupytext drops trailing newlines and a cell that is only normalised keeps its outputs."""
    matched = map_outputs_to_inputs(source.cells, old.cells)
    for i, cell in enumerate(combined.cells):
        if cell.cell_type != "code":
            continue
        j = matched[i]
        if j is None or source_of(old.cells[j]).rstrip() != source_of(cell).rstrip():
            cell.outputs, cell.execution_count = [], None


def write_twin(nb, notebook: Path, twin: Path, state: Path, direction: str) -> str:
    h_nb = input_hash(nb)
    py = save_twin(nb, twin)
    h_py = input_hash(py)
    if h_py == h_nb:
        record(state, h_nb, h_py)
        return direction
    # jupytext normalised a cell (trailing newline, blank lines). The notebook takes the twin's form, keeping
    # its outputs, so both sides hash the same and the next sync says "in sync" instead of conflicting.
    combined = combine_inputs_with_outputs(py, nb)
    keep_matching_outputs(combined, py, nb)
    written = save_notebook(combined, notebook)
    record(state, input_hash(written), h_py)
    return direction


def _sync(notebook: Path, twin: Path, state: Path) -> str:
    if not twin.exists():
        return write_twin(read_notebook(notebook), notebook, twin, state, "created py")
    nb, py = read_notebook(notebook), read_twin(twin)
    h_nb, h_py = input_hash(nb), input_hash(py)
    if h_nb == h_py:
        record(state, h_nb, h_py)
        return "in sync"
    last = json.loads(state.read_text()) if state.exists() else None
    if last is None:
        raise SyncConflict
    nb_changed, py_changed = h_nb != last["ipynb"], h_py != last["py"]
    if nb_changed and py_changed:
        raise SyncConflict
    if not nb_changed and not py_changed:
        raise SyncConflict  # the hashes differ and nothing moved since the last sync: never "in sync"
    if py_changed:
        combined = combine_inputs_with_outputs(py, nb)
        keep_matching_outputs(combined, py, nb)
        written = save_notebook(combined, notebook)
        record(state, input_hash(written), h_py)
        return "py -> ipynb"
    return write_twin(nb, notebook, twin, state, "ipynb -> py")


def sync(notebook: Path, twin: Path, state: Path) -> str:
    """Bring the notebook and the twin into step. Returns the direction; raises SyncConflict."""
    with quiet():
        return _sync(notebook, twin, state)


# The static no-rows check. run() applies it to every selected cell; the tests apply it to pipeline/*.py.
def is_sm_call(node, deep=False) -> bool:
    """sm.<name>(...); with deep, also sm.<a>.<b>(...)."""
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return False
    base = node.func.value
    if isinstance(base, ast.Name):
        return base.id == "sm"
    return deep and isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name) and base.value.id == "sm"


def callee(node) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def only_text_args(node) -> bool:
    """Every argument is a string constant or an sm.* call: the most that print and friends may show."""
    args = list(node.args) + [kw.value for kw in node.keywords]
    return all((isinstance(a, ast.Constant) and isinstance(a.value, str)) or is_sm_call(a) for a in args)


def call_rules(node) -> list[str]:
    rules = []
    name = callee(node.func)
    if name in SHOW_CALLS and not only_text_args(node):
        rules.append(f"{name}() shows something other than text or sm.* output")
    if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
        rules.append(f"call to {node.func.id}() is not allowed")
    if isinstance(node.func, ast.Name) and node.func.id in SHELL_NAMES:
        rules.append(SHELL_CALL)
    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
        if (node.func.value.id, node.func.attr) in BANNED_DOTTED:
            rules.append(f"call to {node.func.value.id}.{node.func.attr}() is not allowed")
    return rules


def is_text_print(node) -> bool:
    """A print of text and sm.* output only. It returns None, so as a last line it renders nothing."""
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print" \
        and only_text_args(node)


def code_rules(lines: list[str]) -> list[str]:
    """Rule breaches in one code cell. Magic and shell lines are commented out before parsing, so the rest of
    the cell is still checked; the magic line itself is a breach."""
    rules = []
    if any(line.lstrip().startswith(("%", "!")) for line in lines):
        rules.append(MAGIC_LINE)
    code = "\n".join("#" + line if line.lstrip().startswith(("%", "!")) else line for line in lines)
    try:
        tree = ast.parse(code)
    except Exception:  # noqa: BLE001 - a cell that does not parse cannot be checked, so it is refused
        return rules + ["cell does not parse, so it cannot be checked"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in ROW_ATTRS:
                rules.append(f"row access .{node.attr}")
            elif node.attr in EXPORT_ATTRS:
                rules.append(f"row export .{node.attr}")
            if node.attr in SHELL_NAMES or (isinstance(node.value, ast.Name) and node.value.id in SHELL_MODULES):
                rules.append(SHELL_CALL)
        elif isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] in SHELL_MODULES for alias in node.names):
                rules.append(SHELL_CALL)
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in SHELL_MODULES or (root == "os" and any(alias.name in SHELL_NAMES for alias in node.names)):
                rules.append(SHELL_CALL)
        if isinstance(node, ast.Slice):
            rules.append("slice, which can show rows")
        if isinstance(node, ast.Call):
            rules += call_rules(node)
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = tree.body[-1].value
        if not (isinstance(last, ast.Constant) or is_sm_call(last, deep=True) or is_text_print(last)):
            rules.append("last line is a bare expression, which renders its value")
    return rules


def split_cells(text: str):
    """(cell number, is markdown, lines) per cell of a percent-format text. Number 0 is the text before the first marker."""
    found, number, markdown, lines = [], 0, False, []
    for line in text.splitlines():
        if line.startswith("# %%"):
            found.append((number, markdown, lines))
            number += 1
            markdown = line.startswith("# %% [markdown]")
            lines = []
        else:
            lines.append(line)
    found.append((number, markdown, lines))
    return found


def row_output_problems(source: str) -> list[str]:
    """Breaches of the no-rows rule in a cell or a whole twin, as "cell <i>: <rule>". Never includes source text."""
    problems = []
    for number, markdown, lines in split_cells(source):
        if markdown:
            # A markdown cell is all comments. A line that is not one would run as code, so it is a breach.
            if any(line.strip() and not line.lstrip().startswith("#") for line in lines):
                problems.append(f"cell {number}: {MARKDOWN_CODE}")
            continue
        problems += [f"cell {number}: {rule}" for rule in code_rules(lines)]
    return problems


def scratch_cell(cell):
    """A copy with no outputs and no count, so what comes back is what this run produced. Tags that would make
    nbclient pass over a selected cell are removed: raises-exception hides its error, and skip-execution (or any
    skip* tag) skips it. So every selected cell runs."""
    cell = copy.deepcopy(cell)
    cell.outputs, cell.execution_count = [], None
    tags = tags_of(cell)
    kept = [tag for tag in tags if not (tag == NO_STOP_TAG or str(tag).startswith(SKIP_PREFIX))]
    if kept != tags:
        cell.metadata["tags"] = kept
    return cell


def execute_on(nb, picked: list[int], notebook: Path, timeout: int | None, kernel: str):
    """Run the picked cells in a fresh scratch notebook on one kernel. Returns it and any error."""
    scratch = nbformat.v4.new_notebook(
        cells=[scratch_cell(nb.cells[i]) for i in picked],
        metadata=copy.deepcopy(nb.metadata),
    )
    client = nbclient.NotebookClient(
        scratch, timeout=timeout, kernel_name=kernel,
        resources={"metadata": {"path": str(notebook.parent)}},
    )
    try:
        client.execute()
        return scratch, None
    except Exception as exc:  # noqa: BLE001 - classified by the caller, the message is never printed
        return scratch, exc


def execute(nb, picked: list[int], notebook: Path, timeout: int | None):
    """Run the picked cells in a scratch notebook. Returns it and the error that stopped it, if any."""
    kernel = nb.metadata.get("kernelspec", {}).get("name") or DEFAULT_KERNEL
    scratch, error = execute_on(nb, picked, notebook, timeout, kernel)
    # NoSuchKernel is jupyter_client's class; nbclient does not re-export it, so match by name.
    if kernel != DEFAULT_KERNEL and type(error).__name__ == "NoSuchKernel":
        scratch, error = execute_on(nb, picked, notebook, timeout, DEFAULT_KERNEL)
    return scratch, error


def failed_cell(scratch, picked: list[int]):
    """(notebook index, ename) of the first executed cell with an error output, or None. This is checked even
    when nbclient did not raise."""
    for k, cell in enumerate(scratch.cells):
        errors = [out for out in cell.outputs if out.get("output_type") == "error"]
        if errors:
            return picked[k], errors[0].get("ename")
    return None


def copy_back(nb, scratch, picked: list[int]) -> bool:
    """Give the notebook the outputs and counts of every cell the run touched. True when any was."""
    touched = False
    for k, i in enumerate(picked):
        ran = scratch.cells[k]
        if ran.execution_count is None and not ran.outputs:
            continue
        nb.cells[i].outputs = ran.outputs
        nb.cells[i].execution_count = ran.execution_count
        touched = True
    return touched


def run(notebook: Path, twin: Path, state: Path, tags: list[str], timeout: int | None = None,
        allow_drive: bool = False) -> int:
    """Sync, then run the code cells that carry one of the tags. Prints one status line."""
    try:
        sync(notebook, twin, state)
    except SyncConflict:
        print(CONFLICT)
        return 3
    with quiet():
        nb, seen = read_stamped(notebook, twin)
    wanted = set(tags)
    picked = [i for i, cell in enumerate(nb.cells)
              if cell.cell_type == "code" and wanted & set(tags_of(cell))]
    listed = shown_tags(tags)
    if not picked:
        print(f"no cells with tags {listed}")
        return 4
    if not allow_drive:
        for i in picked:
            text = source_of(nb.cells[i]).lower()
            if any(marker.lower() in text for marker in DRIVE_MARKERS):
                print(f"refused: cell {i} reads the external drive (run it in VS Code)")
                return 5
    for i in picked:
        problems = row_output_problems(source_of(nb.cells[i]))
        if problems:
            rule = problems[0].split(": ", 1)[1]
            print(f"refused: notebook cell {i} breaks the no-rows rule ({rule})")
            return 6
    started = time.monotonic()
    with quiet():
        scratch, error = execute(nb, picked, notebook, timeout)
        _, now = read_stamped(notebook, twin)
        unchanged = now == seen
        if unchanged and copy_back(nb, scratch, picked):
            written = save_notebook(nb, notebook)
            record(state, input_hash(written), seen[2])
    if not unchanged:
        print(CHANGED)
        return 3
    elapsed = time.monotonic() - started
    failed = failed_cell(scratch, picked)
    if error is None and failed is None:
        # nbclient skips empty cells on purpose; any other selected cell without a count did not run.
        unrun = [i for k, i in enumerate(picked)
                 if scratch.cells[k].execution_count is None and source_of(nb.cells[i]).strip()]
        if unrun:
            print(f"failed: notebook cell {unrun[0]} (tags: {shown_tags(tags_of(nb.cells[unrun[0]]))}) did not run")
            return 1
        print(f"ok: ran {len(picked)} cells (tags: {listed}) in {elapsed:.1f}s")
        return 0
    if isinstance(error, CellTimeoutError):
        # nbclient leaves the count on the cell that timed out; cells after it have none.
        started_k = [k for k, cell in enumerate(scratch.cells) if cell.execution_count is not None]
        if started_k:
            print(f"failed: timeout in notebook cell {picked[max(started_k)]}")
        else:
            print("failed: timeout")
        return 1
    if failed is not None:
        i, ename = failed
        print(f"failed: notebook cell {i} (tags: {shown_tags(tags_of(nb.cells[i]))}), error {shown_ename(ename)}")
        return 1
    print(f"failed: {type(error).__name__}")
    return 2


def main(argv: list[str] | None = None) -> int:
    try:
        return _main(argv)
    except Exception as exc:  # noqa: BLE001 - the class name only, never the message
        print(f"failed: {type(exc).__name__}")
        return 2


def _main(argv: list[str] | None) -> int:
    parser = argparse.ArgumentParser(description="Sync the pipeline twin with the notebook; run tagged cells.")
    parser.add_argument("--root", type=Path, default=ROOT, help="project root (for tests)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sync")
    run_cmd = commands.add_parser("run")
    run_cmd.add_argument("--tags", required=True, help="comma-separated tags, e.g. setup,step4")
    run_cmd.add_argument("--timeout", type=int, default=None, help="seconds per cell")
    run_cmd.add_argument("--allow-drive", action="store_true", help="allow cells that read the external drive")
    args = parser.parse_args(argv)
    notebook, twin, state = args.root / NOTEBOOK, args.root / TWIN, args.root / STATE
    if args.command == "sync":
        try:
            print(f"sync: {sync(notebook, twin, state)}")
        except SyncConflict:
            print(CONFLICT)
            return 3
        return 0
    tags = args.tags.split(",")
    if not all(TAG.fullmatch(tag) for tag in tags):
        print("bad tags: use comma-separated names of [a-z0-9_-]")
        return 64
    return run(notebook, twin, state, tags, timeout=args.timeout, allow_drive=args.allow_drive)


def cli() -> None:
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    # nbclient's kernel threads can keep the interpreter alive after the status line, so exit directly.
    os._exit(code)


if __name__ == "__main__":
    cli()
