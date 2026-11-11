"""Restructure the project notebook from the step files in cells/, without printing its content.

The notebook keeps its title, its first setup cell, the Step 1 cells and the Notes cell. The step
files give the order of everything else.

- Markdown: a step-file markdown cell is replaced by the notebook markdown cell with the same first
  line (an exact copy is preferred, then the first match), so filled-in findings are kept. Without a
  match, the step-file text is used.
- Code: a step-file code cell reuses the outputs of the notebook cell with the same code (comments
  and blank lines ignored; a comment-only cell must match exactly). The reused cell takes the
  step-file source, so comment edits made in the notebook are overwritten by the step file.
- Changed code that no longer matches any step file is not lost: it lands in the Unsorted section
  at the end, with its outputs. The only cells dropped are template cells and duplicate setups.
- A notebook setup cell is a duplicate, and dropped, only when it is identical to the kept setup or
  to a step-file setup. Any other setup cell goes to Unsorted.

The CLI prints counts, indices, cell types and origins. It never prints a cell's source or outputs.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import sys
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

DEFAULT_CELLS_DIR = Path(__file__).resolve().parent.parent / "cells"

STEP1_HEADING = "## Step 1: Event structure (masked scan)"
UNSORTED_HEADING = "## Unsorted (review and move or delete)"
GENERATED_HEADINGS = (STEP1_HEADING, UNSORTED_HEADING)
NOTES_OLD = "## 6. Where the model runs"
NOTES_PREFIX = "## Notes: where the model runs"
NOTES_HEADING = "## Notes: where the model runs (Wear OS or not)"
OTHER_CELLS = "# 7 other cells"
TEMPLATE_MD_PREFIXES = (
    "## 0. Configuration", "## 1. Load", "## 2. Schema", "### Checkpoint: ask Claude",
    "## 3. Split", "## 4. Preprocessing", "## 5. Final test", OTHER_CELLS,
)
TEMPLATE_CODE_RE = re.compile(r"\b(df|TARGET|GROUP_COL|TIME_COL|DROP_COLS|SEED)\b")
GENERATED = "generated"


class Plan(list):
    """One dict per output cell. `drops` holds the counts of input cells that were not kept."""

    drops: dict


def _text(source) -> str:
    """A cell source as one string (Jupyter JSON stores it as a list of lines)."""
    return "".join(source) if isinstance(source, list) else source


def _first_line(text: str) -> str:
    """The first non-blank line, stripped."""
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


def _lines(text: str) -> list[str]:
    """Notebook style: every line keeps its newline except the last."""
    return text.splitlines(keepends=True)


def _unprefix(line: str) -> str:
    """Remove the percent-file comment prefix from a markdown line."""
    if line.startswith("# "):
        return line[2:]
    if line.strip() == "#":
        return ""
    return line


def _finish_block(cell_type: str, title: str | None, body: list[str]) -> dict | None:
    if cell_type == "markdown":
        body = [_unprefix(line) for line in body]
    while body and not body[0].strip():
        body.pop(0)
    while body and not body[-1].strip():
        body.pop()
    if not body:
        return None
    if title is not None:
        body.insert(0, f"# {title}")
    return {"cell_type": cell_type, "source": "\n".join(body), "title": title}


def parse_percent_file(text: str) -> list[dict]:
    """Parse a jupytext-style percent file. Returns cells as
    {"cell_type": "code"|"markdown", "source": str, "title": str|None}.
    - Everything before the first line starting with '# %%' is a header: dropped.
    - '# %% [markdown]' starts a markdown cell; each line has a leading '# ' or a lone '#' removed.
    - '# %%' or '# %% <title>' starts a code cell; title = text after '# %%' stripped, or None.
      If title is set, the code cell source starts with the line '# <title>'.
    - Strip leading/trailing blank lines of each cell; skip cells that end up empty."""
    cells = []
    current = None  # (cell_type, title, body lines) of the block being read
    for line in text.splitlines():
        if line.startswith("# %%"):
            if current is not None:
                cells.append(_finish_block(*current))
            rest = line[4:].strip()
            if rest.startswith("[markdown]"):
                current = ("markdown", None, [])
            else:
                current = ("code", rest or None, [])
        elif current is not None:
            current[2].append(line)
    if current is not None:
        cells.append(_finish_block(*current))
    return [cell for cell in cells if cell is not None]


def normalize_code(src: str) -> str:
    """For matching: drop blank lines and lines whose stripped form starts with '#';
    strip each remaining line's trailing whitespace; join with '\\n'."""
    kept = []
    for line in src.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            kept.append(line.rstrip())
    return "\n".join(kept)


def is_template_cell(cell: dict) -> bool:
    """Obsolete template cells from the original scaffold.
    code: normalize_code(source) matches regex r'\\b(df|TARGET|GROUP_COL|TIME_COL|DROP_COLS|SEED)\\b'
    (comments do not count).
    markdown: first non-blank line (stripped) starts with one of:
      '## 0. Configuration', '## 1. Load', '## 2. Schema', '### Checkpoint: ask Claude',
      '## 3. Split', '## 4. Preprocessing', '## 5. Final test', '# 7 other cells'."""
    text = _text(cell["source"])
    if cell["cell_type"] == "code":
        return TEMPLATE_CODE_RE.search(normalize_code(text)) is not None
    if cell["cell_type"] == "markdown":
        return _first_line(text).startswith(TEMPLATE_MD_PREFIXES)
    return False


def is_setup_cell(cell: dict) -> bool:
    """code cell whose normalize_code contains 'import safe_ml as sm' and 'sys.path.insert'
    and NOT 'sensor_features' (step 3's setup is a different, step-specific cell)."""
    if cell.get("cell_type") != "code":
        return False
    code = normalize_code(_text(cell["source"]))
    return "import safe_ml as sm" in code and "sys.path.insert" in code and "sensor_features" not in code


def _is_title(cell: dict) -> bool:
    if cell.get("cell_type") != "markdown":
        return False
    first = _first_line(_text(cell["source"]))
    return first.startswith("# ") and not first.startswith(OTHER_CELLS)


def _is_generated_heading(cell: dict) -> bool:
    return cell.get("cell_type") == "markdown" and _text(cell["source"]).strip() in GENERATED_HEADINGS


def _is_event_code(cell: dict) -> bool:
    return cell.get("cell_type") == "code" and "event_structure_report" in _text(cell["source"])


def _is_notes(cell: dict) -> bool:
    return cell.get("cell_type") == "markdown" and _first_line(_text(cell["source"])).startswith(
        (NOTES_OLD, NOTES_PREFIX))


def _new_cell(cell_type: str, source: str) -> dict:
    cell = {"cell_type": cell_type, "metadata": {}, "source": _lines(source)}
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def _keep(cells: list[dict], index: int) -> tuple[dict, str]:
    return copy.deepcopy(cells[index]), f"notebook #{index}"


def _with_notes_heading(cell: dict) -> dict:
    """Replace the first non-blank line of a Notes cell with the new heading."""
    cell = copy.deepcopy(cell)
    parts = _text(cell["source"]).splitlines(keepends=True)
    k = next(i for i, part in enumerate(parts) if part.strip())
    parts[k] = NOTES_HEADING + ("\n" if parts[k].endswith("\n") else "")
    cell["source"] = parts
    return cell


def _match_markdown(cells: list[dict], candidates: list[int], text: str) -> int | None:
    """The notebook markdown cell that stands in for a step-file markdown cell: an exact copy if
    there is one, otherwise the first candidate with the same first line."""
    first = _first_line(text)
    same_line = [i for i in candidates if _first_line(_text(cells[i]["source"])) == first]
    exact = [i for i in same_line if _text(cells[i]["source"]) == text]
    found = exact or same_line
    return found[0] if found else None


def _match_code(cells: list[dict], pending: dict[int, str], text: str) -> int | None:
    """The first notebook code cell with the same code. A comment-only step cell has no code to
    compare, so its stripped text must match a notebook cell's stripped text exactly."""
    key = normalize_code(text)
    if key:
        return next((i for i, norm in pending.items() if norm == key), None)
    stripped = text.strip()
    return next((i for i in pending if _text(cells[i]["source"]).strip() == stripped), None)


def _tidy(cell: dict) -> None:
    """Code cells always carry outputs and execution_count; markdown cells never do."""
    if cell["cell_type"] == "code":
        cell.setdefault("execution_count", None)
        cell.setdefault("outputs", [])
    else:
        cell.pop("outputs", None)
        cell.pop("execution_count", None)
    cell.setdefault("metadata", {})


def _assign_ids(cells: list[dict]) -> None:
    """Keep each cell's id when it is a unique string; give every other cell a new id."""
    taken: set[str] = set()
    needs_id = []
    for cell in cells:
        cid = cell.get("id")
        if isinstance(cid, str) and cid not in taken:
            taken.add(cid)
        else:
            needs_id.append(cell)
    for cell in needs_id:
        cid = uuid.uuid4().hex[:8]
        while cid in taken:
            cid = uuid.uuid4().hex[:8]
        taken.add(cid)
        cell["id"] = cid


def build_notebook(nb: dict, step_files: list[tuple[str, str]]) -> tuple[dict, Plan]:
    """nb: loaded notebook JSON (nbformat 4). step_files: [(filename, text)] sorted by name.
    Returns (new_nb, plan). plan has one entry per output cell:
    {"type": "code"|"markdown", "origin": "notebook #<i>" | "<filename> #<j>" | "generated",
     "outputs": <int count>}. The drop counts for plan_summary() are stored on plan.drops."""
    cells = nb["cells"]
    # Headings written by an earlier run are regenerated below, so they are not kept.
    used = {i for i, cell in enumerate(cells) if _is_generated_heading(cell)}
    drops = {"dropped_template": 0, "dropped_duplicate_setup": 0, "unsorted": 0}

    # Classify notebook cells: title, setup, step 1, notes. Templates are checked after matching.
    title = None
    if cells and _is_title(cells[0]):
        title = 0
        used.add(0)
    setup_cells = [i for i, cell in enumerate(cells) if i not in used and is_setup_cell(cell)]
    kept_setups = [i for i in setup_cells if not is_template_cell(cells[i])]
    setup = kept_setups[0] if kept_setups else None
    if setup is not None:
        used.add(setup)
    step1 = [i for i, cell in enumerate(cells) if i not in used and _is_event_code(cell)]
    used.update(step1)
    notes = next((i for i, cell in enumerate(cells) if i not in used and _is_notes(cell)), None)
    if notes is not None:
        used.add(notes)

    # A setup cell is a duplicate only when identical to the kept setup or to a step-file setup.
    parsed = [(name, parse_percent_file(text)) for name, text in sorted(step_files, key=lambda f: f[0])]
    setup_keys = {normalize_code(_text(cells[setup]["source"]))} if setup is not None else set()
    setup_keys |= {normalize_code(cell["source"]) for _, step in parsed for cell in step if is_setup_cell(cell)}
    for i in setup_cells:
        if i != setup and normalize_code(_text(cells[i]["source"])) in setup_keys:
            used.add(i)
            drops["dropped_duplicate_setup"] += 1

    # Matching runs before the template check, so a template-looking cell can still be reused.
    md_pending = [i for i, cell in enumerate(cells)
                  if i not in used and cell.get("cell_type") == "markdown" and not is_template_cell(cell)]
    pending = {i: normalize_code(_text(cells[i]["source"])) for i, cell in enumerate(cells)
               if i not in used and cell.get("cell_type") == "code"}
    body = []
    for name, step in parsed:
        for j, cell in enumerate(step):
            origin = f"{name} #{j}"
            if cell["cell_type"] == "markdown":
                match = _match_markdown(cells, md_pending, cell["source"])
                if match is None:
                    body.append((_new_cell("markdown", cell["source"]), origin))
                else:
                    md_pending.remove(match)
                    used.add(match)
                    body.append((copy.deepcopy(cells[match]), origin))
            elif is_setup_cell(cell):
                drops["dropped_duplicate_setup"] += 1
            else:
                match = _match_code(cells, pending, cell["source"])
                if match is None:
                    body.append((_new_cell("code", cell["source"]), origin))
                else:
                    del pending[match]
                    used.add(match)
                    reused = copy.deepcopy(cells[match])
                    reused["source"] = _lines(cell["source"])
                    body.append((reused, origin))

    for i, cell in enumerate(cells):
        if i not in used and is_template_cell(cell):
            used.add(i)
            drops["dropped_template"] += 1
    unsorted = [i for i in range(len(cells)) if i not in used]
    drops["unsorted"] = len(unsorted)

    out = []
    if title is not None:
        out.append(_keep(cells, title))
    if setup is not None:
        out.append(_keep(cells, setup))
    if step1:
        out.append((_new_cell("markdown", STEP1_HEADING), GENERATED))
        out.extend(_keep(cells, i) for i in step1)
    out.extend(body)
    if notes is not None:
        out.append((_with_notes_heading(cells[notes]), f"notebook #{notes}"))
    if unsorted:
        out.append((_new_cell("markdown", UNSORTED_HEADING), GENERATED))
        out.extend(_keep(cells, i) for i in unsorted)

    new_cells = []
    plan = Plan()
    for cell, origin in out:
        _tidy(cell)
        new_cells.append(cell)
        plan.append({"type": cell["cell_type"], "origin": origin, "outputs": len(cell.get("outputs", []))})
    _assign_ids(new_cells)
    plan.drops = drops
    new_nb = {key: new_cells if key == "cells" else copy.deepcopy(value) for key, value in nb.items()}
    return new_nb, plan


def plan_summary(nb: dict, plan: list[dict]) -> dict:
    """{'cells_before', 'cells_after', 'reused_with_outputs', 'from_cells_files',
       'generated', 'dropped_template', 'dropped_duplicate_setup', 'unsorted'}
    The three drop counts are the ones build_notebook recorded on the plan it returned."""
    drops = getattr(plan, "drops", {})
    from_files = [e for e in plan if not e["origin"].startswith("notebook #") and e["origin"] != GENERATED]
    return {
        "cells_before": len(nb["cells"]),
        "cells_after": len(plan),
        "reused_with_outputs": sum(1 for e in from_files if e["outputs"] > 0),
        "from_cells_files": len(from_files),
        "generated": sum(1 for e in plan if e["origin"] == GENERATED),
        "dropped_template": drops.get("dropped_template", 0),
        "dropped_duplicate_setup": drops.get("dropped_duplicate_setup", 0),
        "unsorted": drops.get("unsorted", 0),
    }


def _write_notebook(path: Path, nb: dict) -> None:
    """Dump to a temp file in the same folder, copy the old file's mode, then replace the notebook,
    so a failed write leaves the original as it was. Ids are present, so nbformat_minor is at least 5."""
    nb = {**nb, "nbformat_minor": max(nb.get("nbformat_minor", 0), 5)}
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(nb, handle, indent=1, ensure_ascii=False)
            handle.write("\n")
        shutil.copymode(path, tmp_name)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Restructure the project notebook from the cells/ step files. Prints counts, "
                    "indices, cell types and origins only, never cell content.")
    parser.add_argument("notebook_path", help="notebook to restructure (backed up, then replaced in place)")
    parser.add_argument("--cells-dir", default=str(DEFAULT_CELLS_DIR), help="folder with the step files (*.py)")
    parser.add_argument("--dry-run", action="store_true", help="print the planned layout and write nothing")
    args = parser.parse_args(argv)

    nb_path = Path(args.notebook_path)
    cells_dir = Path(args.cells_dir)
    if not nb_path.is_file():
        print(f"error: notebook not found: {nb_path}", file=sys.stderr)
        return 1
    if not cells_dir.is_dir():
        print(f"error: cells folder not found: {cells_dir}", file=sys.stderr)
        return 1
    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
    except ValueError:
        print("error: not valid JSON", file=sys.stderr)
        return 1
    if not isinstance(nb, dict) or not isinstance(nb.get("cells"), list):
        print("error: JSON has no cells list", file=sys.stderr)
        return 1

    step_files = [(path.name, path.read_text(encoding="utf-8"))
                  for path in sorted(cells_dir.glob("*.py")) if path.is_file()]
    new_nb, plan = build_notebook(nb, step_files)
    for index, entry in enumerate(plan):
        print(f"{index}  {entry['type']}  {entry['origin']}  outputs={entry['outputs']}")
    for key, value in plan_summary(nb, plan).items():
        print(f"{key}: {value}")
    if args.dry_run:
        return 0

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = nb_path.with_name(f"{nb_path.name}.bak-{stamp}")
    shutil.copy2(nb_path, backup)
    print(f"backup: {backup}")
    _write_notebook(nb_path, new_nb)
    print(f"written: {nb_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
