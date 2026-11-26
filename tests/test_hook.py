"""Tests for the PreToolUse privacy guard (.claude/hooks/block_data_access.py).

The hook runs as a subprocess against a SYNTHETIC project in tmp_path. Exit 0 is
allowed, exit 2 is blocked. Nothing under data/, notebooks/ or the external drive
is read or listed: those paths appear only as strings in the hook payloads.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parent.parent / ".claude" / "hooks" / "block_data_access.py"
ALLOWED, BLOCKED = 0, 2
OK_SCRIPT = 'print("ok")\n'
BAD_ROOT = 'ROOT = "/run/media/orion/x"\n'


@pytest.fixture
def root(tmp_path):
    for name in ("src", "tests", "reports", ".claude"):
        (tmp_path / name).mkdir()
    return tmp_path


def fill(value, root):
    """Replace {root} with the project path in every string of a tool input."""
    if isinstance(value, str):
        return value.replace("{root}", str(root))
    if isinstance(value, dict):
        return {k: fill(v, root) for k, v in value.items()}
    return value


def run_hook(root, tool, tool_input, files):
    """files: name -> text, ("link", target) for a symlink, ("exec", text) for an executable."""
    for name, value in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, tuple) and value[0] == "link":
            os.symlink(value[1], path)
        elif isinstance(value, tuple) and value[0] == "exec":
            path.write_text(value[1])
            path.chmod(0o755)
        else:
            path.write_text(value)
    event = {"tool_name": tool, "tool_input": fill(tool_input, root), "cwd": str(root)}
    env = {**os.environ, "CLAUDE_PROJECT_DIR": str(root)}
    return subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps(event), capture_output=True, text=True, env=env, timeout=30,
    )


ALLOW_CASES = [
    pytest.param("Bash", {"command": "uv run pytest -q tests"}, {}, id="pytest"),
    pytest.param("Bash", {"command": "uv run python -m pytest -q tests"}, {}, id="python-m-pytest"),
    pytest.param("Bash", {"command": "ls src"}, {}, id="ls-src"),
    pytest.param("Bash", {"command": 'uv run python -c "print(1)"'}, {}, id="python-c"),
    pytest.param("Bash", {"command": 'find src -name "*.py"'}, {}, id="find-by-name"),
    pytest.param("Bash", {"command": "python {root}/src/ok.py"},
                 {"src/ok.py": OK_SCRIPT}, id="run-harmless-script"),
    pytest.param("Bash", {"command": "bash run.sh"}, {"run.sh": "echo hello\n"},
                 id="run-harmless-shell"),
    pytest.param("Bash", {"command": "cat reports/x.json"}, {"reports/x.json": "{}\n"},
                 id="cat-report-json"),
    pytest.param("Bash", {"command": "python3 -c \"import json;json.load(open('.claude/settings.json'))\""},
                 {}, id="settings-json-check"),
    pytest.param("Read", {"file_path": "reports/x.json"}, {"reports/x.json": "{}\n"},
                 id="read-report-json"),
    pytest.param("Read", {"file_path": "src/safe_ml.py"}, {"src/safe_ml.py": "X = 1\n"},
                 id="read-src"),
    pytest.param("Write", {"file_path": "{root}/src/new.py", "content": "X = 2\n"}, {},
                 id="write-src"),
    pytest.param("Grep", {"pattern": "X", "path": "src"}, {}, id="grep-src"),
    pytest.param("Glob", {"pattern": "src/**/*.py"}, {}, id="glob-src"),
    pytest.param("Glob", {"pattern": "reports/*.json"}, {}, id="glob-reports-json"),
    pytest.param("WebFetch", {"url": "https://example.com"}, {}, id="other-tool"),
    pytest.param("Monitor", {"command": "uv run pytest -q tests"}, {}, id="monitor-pytest"),
    pytest.param("mcp__docs__search", {"query": "hello", "limit": 3}, {}, id="mcp-no-paths"),
    pytest.param("mcp__files__read", {"path": "{root}/src/safe_ml.py"},
                 {"src/safe_ml.py": "X = 1\n"}, id="mcp-src-path"),
]

BLOCK_CASES = [
    # Bash: command text
    pytest.param("Bash", {"command": 'ls "/run/media/orion/My Passport/LarField"'}, {},
                 "external data root", id="ls-external-drive"),
    pytest.param("Bash", {"command": 'python3 script.py "/run/media/x"'},
                 {"script.py": OK_SCRIPT}, "external data root", id="script-arg-external-path"),
    pytest.param("Bash", {"command": "cat data/x.csv"}, {}, "data/ or notebooks/",
                 id="cat-data-dir"),
    # Bash: scripts the command runs
    pytest.param("Bash", {"command": "python {root}/scratch.py"}, {"scratch.py": BAD_ROOT},
                 "external data root", id="script-external-root"),
    pytest.param("Bash", {"command": "python {root}/scratch.py"},
                 {"scratch.py": 'open("data/raw.csv")\n'}, "data/ or notebooks/",
                 id="script-data-dir"),
    pytest.param("Bash", {"command": "python {root}/scratch.py"},
                 {"scratch.py": 'import pickle\npickle.load(open(p + "/data.pkl", "rb"))\n'},
                 "data-like file", id="script-pkl"),
    pytest.param("Bash", {"command": "bash run.sh"}, {"run.sh": "cat notebooks/a\n"},
                 "data/ or notebooks/", id="shell-script-notebooks"),
    pytest.param("Bash", {"command": "python missing_file.py"}, {}, "cannot inspect script",
                 id="missing-script"),
    pytest.param("Bash", {"command": "echo ok && python {root}/scratch.py"},
                 {"scratch.py": BAD_ROOT}, "external data root", id="chained-script"),
    pytest.param("Bash", {"command": "echo $(python {root}/scratch.py)"},
                 {"scratch.py": BAD_ROOT}, "external data root", id="command-substitution"),
    pytest.param("Bash", {"command": "uv run --with numpy python {root}/scratch.py"},
                 {"scratch.py": BAD_ROOT}, "external data root", id="uv-run-with-option"),
    pytest.param("Bash", {"command": "env A=1 timeout 5 python {root}/scratch.py"},
                 {"scratch.py": BAD_ROOT}, "external data root", id="env-timeout-wrappers"),
    pytest.param("Bash", {"command": "./job.py"}, {"job.py": BAD_ROOT},
                 "external data root", id="direct-exec-script"),
    pytest.param("Bash", {"command": "cat {root}/run.sh | bash"}, {"run.sh": OK_SCRIPT},
                 "from a pipe", id="piped-into-shell"),
    pytest.param("Bash", {"command": "python {root}/big.py"}, {"big.py": "#" * 1_000_001},
                 "larger than 1 MB", id="script-too-large"),
    pytest.param("Bash", {"command": 'echo "unterminated'}, {}, "unparseable command",
                 id="unparseable"),
    # Read / Edit / Write / NotebookEdit
    pytest.param("Read", {"file_path": "/run/media/orion/x/y.txt"}, {}, "external data root",
                 id="read-external"),
    pytest.param("Read", {"file_path": "{root}/LarField/a.txt"}, {}, "external data root",
                 id="read-marker-in-project-path"),
    pytest.param("Edit", {"file_path": "{root}/My Passport/a.txt", "old_string": "a",
                          "new_string": "b"}, {}, "external data root", id="edit-marker-case"),
    pytest.param("Read", {"file_path": "{root}/data/raw.txt"}, {}, "Read on data/raw.txt",
                 id="read-data-dir"),
    pytest.param("Read", {"file_path": "{root}/reports/raw.pkl"}, {},
                 "Read on reports/raw.pkl", id="read-pkl-in-reports"),
    pytest.param("Write", {"file_path": "{root}/data/raw.txt", "content": "x"}, {},
                 "Write on data/raw.txt", id="write-data-dir"),
    pytest.param("NotebookEdit", {"notebook_path": "{root}/notebooks/a.ipynb", "new_source": "x"},
                 {}, "NotebookEdit on notebooks/a.ipynb", id="notebook-edit"),
    # Grep / Glob
    pytest.param("Grep", {"pattern": "x"}, {}, "Grep in '.'", id="grep-project-root"),
    pytest.param("Grep", {"pattern": "x", "path": "/mnt"}, {}, "external mount",
                 id="grep-mnt"),
    pytest.param("Glob", {"pattern": "**/*.pkl"}, {}, "Glob pattern", id="glob-pkl"),
    pytest.param("Glob", {"pattern": "**/data/*.txt"}, {}, "Glob pattern", id="glob-data-dir"),
    pytest.param("Glob", {"pattern": "*"}, {}, "Glob in '.'", id="glob-project-root"),
    pytest.param("Glob", {"pattern": "*.txt", "path": "/run/media"}, {}, "external data root",
                 id="glob-external-path"),
    # R1: fail closed on hook errors
    pytest.param("Read", {"file_path": "{root}/src/a\u0000.txt"}, {}, "guard error: ValueError",
                 id="fail-closed-nul-byte"),
    # R6: Monitor runs commands like Bash; MCP tools are scanned for local paths
    pytest.param("Monitor", {"command": "uv run python scratch/mod.py"},
                 {"scratch/mod.py": BAD_ROOT}, "external data root", id="monitor-script"),
    pytest.param("Monitor", {"command": "tail -f data/log.txt"}, {},
                 "data/ or notebooks/", id="monitor-data-dir"),
    pytest.param("mcp__files__read", {"path": "{root}/notebooks/a.txt"}, {},
                 "MCP tool argument points at", id="mcp-notebooks-path"),
    pytest.param("mcp__files__read", {"items": [{"p": "/run/media/orion/x"}]}, {},
                 "external data root", id="mcp-nested-external"),
    # R3: external drive without the marker
    pytest.param("Bash", {"command": "tree -L 4 /run"}, {}, "names /run, /media or /mnt",
                 id="tree-run"),
    pytest.param("Bash", {"command": "find /run -maxdepth 5 -type d"}, {},
                 "names /run, /media or /mnt", id="find-run"),
    pytest.param("Bash", {"command": "ls '/run/med'ia/orion"}, {},
                 "names /run, /media or /mnt", id="quoted-run-split"),
    pytest.param("Bash", {"command": "lsblk -o MOUNTPOINT | xargs -I{} ls {}"}, {},
                 "piped into another command", id="lsblk-piped"),
    pytest.param("Bash", {"command": "mount | grep sda"}, {},
                 "piped into another command", id="mount-piped"),
    pytest.param("Grep", {"pattern": "x", "path": "/run"}, {}, "external mount /run",
                 id="grep-run-root"),
]


@pytest.mark.parametrize("tool, tool_input, files", ALLOW_CASES)
def test_allowed(root, tool, tool_input, files):
    proc = run_hook(root, tool, tool_input, files)
    assert proc.returncode == ALLOWED, proc.stderr


@pytest.mark.parametrize("tool, tool_input, files, reason", BLOCK_CASES)
def test_blocked(root, tool, tool_input, files, reason):
    proc = run_hook(root, tool, tool_input, files)
    assert proc.returncode == BLOCKED, proc.stderr
    assert "BLOCKED by privacy guard" in proc.stderr
    assert reason in proc.stderr


# Round 2: fixes from the Opus review (R2-R9). Same synthetic project, same hook.
ALLOW2 = [
    # R2: searches whose targets are inside src/ and tests/
    pytest.param("Bash", {"command": "cd src && grep -rn def ."}, {"src/a.py": "def f(): pass\n"},
                 id="r2-grep-r-in-src"),
    pytest.param("Bash", {"command": "du -sh src"}, {"src/a.py": "X = 1\n"}, id="r2-du-src"),
    pytest.param("Bash", {"command": "ls -R src"}, {"src/a.py": "X = 1\n"}, id="r2-ls-R-src"),
    pytest.param("Bash", {"command": "git diff -- src/a.py"}, {"src/a.py": "X = 1\n"},
                 id="r2-git-diff-path"),
    pytest.param("Bash", {"command": "rg foo src tests"}, {"src/a.py": "X = 1\n"}, id="r2-rg-src-tests"),
    # R4: runners on local files that are clean
    pytest.param("Bash", {"command": "python -m pip --version"}, {}, id="r4-module-pip"),
    pytest.param("Bash", {"command": "python3 -m json.tool reports/x.json"}, {"reports/x.json": "{}\n"},
                 id="r4-json-tool"),
    # R5: pytest on tests/
    pytest.param("Bash", {"command": "pytest tests/test_x.py::test_y"}, {"tests/test_x.py": OK_SCRIPT},
                 id="r5-pytest-node-id"),
    pytest.param("Bash", {"command": "pytest"}, {}, id="r5-pytest-no-args"),
    pytest.param("Bash", {"command": "pytest"}, {"tests/test_x.py": BAD_ROOT}, id="r5-pytest-no-args-tests-exempt"),
    # R7: cd tracking
    pytest.param("Bash", {"command": "cd scratch && python ../src/ok.py"},
                 {"src/ok.py": OK_SCRIPT, "scratch/x.txt": "x\n"}, id="r7-cd-relative-script"),
    # R8: readers are fine in src/ and tests/, and in clean imports
    pytest.param("Bash", {"command": "python {root}/src/x.py"},
                 {"src/x.py": "import pandas as pd\npd.read_pickle('a')\n"}, id="r8-reader-in-src"),
    pytest.param("Bash", {"command": "python {root}/tests/x.py"},
                 {"tests/x.py": "import pandas as pd\npd.read_csv('a')\n"}, id="r8-reader-in-tests"),
    pytest.param("Bash", {"command": "python {root}/scratch/x.py"},
                 {"scratch/x.py": "import helper\nprint(helper.X)\n", "scratch/helper.py": "X = 1\n"},
                 id="r8-clean-import"),
    # R9: false positives
    pytest.param("Bash", {"command": "git commit -m 'add data split helper'"}, {},
                 id="r9-git-message"),
    pytest.param("Bash", {"command": "cat > src/x.py <<'EOF'\nit's fine\nEOF"}, {},
                 id="r9-heredoc-apostrophe"),
    pytest.param("Bash", {"command": "cat > src/feat.py <<'EOF'\ndef f(d):\n    return d[\"data\"]\nEOF"}, {},
                 id="r9-heredoc-write-src-data-key"),
    pytest.param("Bash", {"command": "cat > src/feat.py <<'EOF'\nimport json\nopen('out.json')\nEOF"}, {},
                 id="r9-heredoc-write-src-json"),
    pytest.param("Bash", {"command": "cat > tests/fixtures/x.txt <<'EOF'\nd[\"data\"]\nEOF"}, {},
                 id="r9-heredoc-write-tests"),
    pytest.param("Bash", {"command": "uv run python - <<'EOF'\nimport src.safe_ml as sm\nprint(sm.mask_key('a'))\nEOF"},
                 {"src/safe_ml.py": "X = 1\n"}, id="r9-stdin-import-src"),
    pytest.param("Write", {"file_path": "{root}/tests/fixtures/synthetic_event.json", "content": "{}"}, {},
                 id="r9-write-tests-json"),
    pytest.param("Read", {"file_path": "{root}/tests/fixtures/x.json"}, {"tests/fixtures/x.json": "{}\n"},
                 id="r9-read-tests-json"),
    pytest.param("Edit", {"file_path": "{root}/src/safe_ml.py", "old_string": "a", "new_string": "b"},
                 {"src/safe_ml.py": "X = 1\n"}, id="r9-edit-src"),
]

BLOCK2 = [
    # R1: fail closed for Bash too
    pytest.param("Bash", {"command": "python3 {root}/scratch/a\u0000.py"}, {}, "guard error",
                 id="r1-nul-in-script-path"),
    # R2: recursive search and dumps
    pytest.param("Bash", {"command": "grep -r x ."}, {}, "reaches .", id="r2-grep-r-root"),
    pytest.param("Bash", {"command": "rg 'arousal'"}, {}, "reaches .", id="r2-rg-no-path"),
    pytest.param("Bash", {"command": "grep -rn x /etc"}, {}, "reaches /etc", id="r2-grep-outside"),
    pytest.param("Bash", {"command": "git diff"}, {}, "reaches .", id="r2-git-diff-root"),
    pytest.param("Bash", {"command": "find . -name x"}, {}, "reaches .", id="r2-find-root"),
    pytest.param("Bash", {"command": "tree"}, {}, "reaches .", id="r2-tree-root"),
    pytest.param("Bash", {"command": "ls -R"}, {}, "reaches .", id="r2-ls-R-root"),
    pytest.param("Bash", {"command": "grep -r x notebooks"}, {"notebooks/a.txt": "x\n"}, "notebooks",
                 id="r2-grep-notebooks"),
    pytest.param("Bash", {"command": "grep -r x src"},
                 {"src/nblink": ("link", "../notebooks"), "notebooks/a.txt": "x\n"},
                 "symlink into a blocked path", id="r2-grep-symlink-dir"),
    pytest.param("Bash", {"command": "cat src/nblink/a.txt"},
                 {"src/nblink": ("link", "../notebooks"), "notebooks/a.txt": "x\n"},
                 "notebooks", id="r2-cat-through-symlink"),
    pytest.param("Bash", {"command": "head -c 5 src/*/*"},
                 {"src/nblink": ("link", "../notebooks"), "notebooks/a.txt": "x\n"},
                 "symlink into a blocked path", id="r2-glob-symlink"),
    # R3: /run without the marker, and drive discovery
    pytest.param("Bash", {"command": "du -sh /run"}, {}, "names /run", id="r3-du-run"),
    # R4: more runners and modules
    pytest.param("Bash", {"command": "ipython scratch/mod.py"}, {"scratch/mod.py": BAD_ROOT},
                 "external data root", id="r4-ipython"),
    pytest.param("Bash", {"command": "node run.js"}, {"run.js": BAD_ROOT}, "external data root",
                 id="r4-node"),
    pytest.param("Bash", {"command": "perl x.pl"}, {"x.pl": BAD_ROOT}, "external data root",
                 id="r4-perl"),
    pytest.param("Bash", {"command": "jupyter nbconvert --execute analysis"}, {}, "jupyter nbconvert",
                 id="r4-jupyter-nbconvert"),
    pytest.param("Bash", {"command": "python -m scratch.mod"}, {"scratch/mod.py": BAD_ROOT},
                 "external data root", id="r4-module-resolved"),
    pytest.param("Bash", {"command": "python -m http.server"}, {}, "not allowed", id="r4-http-server"),
    pytest.param("Bash", {"command": "python -m unknownmod"}, {}, "cannot inspect python -m",
                 id="r4-unknown-module"),
    pytest.param("Bash", {"command": "scratch/peek"}, {"scratch/peek": ("exec", '#!/usr/bin/env python3\nprint(open("/run/media/orion/x").read())\n')},
                 "external data root", id="r4-direct-exec-extensionless"),
    pytest.param("Bash", {"command": "uv run scratch/peek"}, {"scratch/peek": ("exec", '#!/usr/bin/env python3\nprint(open("/run/media/orion/x").read())\n')},
                 "external data root", id="r4-uv-run-extensionless"),
    # R5: pytest exemption only for tests/
    pytest.param("Bash", {"command": "uv run pytest -s scratch/test_real.py"},
                 {"scratch/test_real.py": BAD_ROOT}, "external data root", id="r5-pytest-scratch-file"),
    pytest.param("Bash", {"command": "pytest scratch/test_real.py"},
                 {"scratch/conftest.py": BAD_ROOT, "scratch/test_real.py": OK_SCRIPT},
                 "external data root", id="r5-conftest-beside"),
    pytest.param("Bash", {"command": "cd scratch && pytest"}, {"scratch/test_real.py": BAD_ROOT},
                 "external data root", id="r5-pytest-in-scratch"),
    pytest.param("Bash", {"command": "pytest"}, {"scratch/test_real.py": BAD_ROOT},
                 "external data root", id="r5-pytest-no-args-collects-scratch"),
    # R6: Monitor and MCP
    pytest.param("Monitor", {"command": "uv run python scratch/mod.py"}, {"scratch/mod.py": BAD_ROOT},
                 "external data root", id="r6-monitor-script"),
    # R7: cd tracking
    pytest.param("Bash", {"command": "cd src/nblink && ls"},
                 {"src/nblink": ("link", "../notebooks"), "notebooks/a.txt": "x\n"}, "cd into",
                 id="r7-cd-into-symlink"),
    pytest.param("Bash", {"command": "cd scratch && uv run python importer.py"},
                 {"scratch/importer.py": "from helper import ROOT\n", "scratch/helper.py": BAD_ROOT},
                 "external data root", id="r7-cd-then-import"),
    pytest.param("Bash", {"command": "cd scratch && python envpeek.py"},
                 {"scratch/envpeek.py": "import os\nprint(os.environ)\n"}, "os.environ",
                 id="r7-cd-then-environ"),
    # R8: data readers and local imports
    pytest.param("Bash", {"command": "python {root}/scratch/x.py"},
                 {"scratch/x.py": "import pandas as pd\npd.read_pickle('a')\n"}, "read_pickle",
                 id="r8-reader-outside-src"),
    pytest.param("Bash", {"command": "python {root}/scratch/x.py"},
                 {"scratch/x.py": "import helper\n", "scratch/helper.py": "import os\nos.getenv('A')\n"},
                 "getenv", id="r8-import-followed"),
    # R9: stdin code is scanned, data writes into scratch are not allowed
    pytest.param("Bash", {"command": "python - <<EOF\nopen(\"data/x.csv\")\nEOF"}, {},
                 "data/ or notebooks/", id="r9-stdin-data-dir"),
    pytest.param("Bash", {"command": "python - <<'EOF'\nimport pandas as pd\npd.read_csv(p)\nEOF"}, {},
                 "read_csv", id="r9-stdin-reader"),
    pytest.param("Bash", {"command": "cat > out.txt <<'EOF'\nopen(\"data/x.csv\")\nEOF"}, {},
                 "data/ or notebooks/", id="r9-write-outside-scope-keeps-body"),
]


@pytest.mark.parametrize("tool, tool_input, files", ALLOW2)
def test_round2_allowed(root, tool, tool_input, files):
    proc = run_hook(root, tool, tool_input, files)
    assert proc.returncode == ALLOWED, proc.stderr


@pytest.mark.parametrize("tool, tool_input, files, reason", BLOCK2)
def test_round2_blocked(root, tool, tool_input, files, reason):
    proc = run_hook(root, tool, tool_input, files)
    assert proc.returncode == BLOCKED, proc.stderr
    assert "BLOCKED by privacy guard" in proc.stderr
    assert reason in proc.stderr


# The reviewer's probe matrix (scratchpad/hookprobe/cases.txt and cases2.txt), rebuilt as tests.
# Two expectations of the probe contradict each other on the same Grep/Glob tree; see the notes.
PROBE_FILES = {
    "notebooks/fake.txt": "x\n",
    "src/ok.py": OK_SCRIPT,
    "src/nblink": ("link", "../notebooks"),
    "src/extlink": ("link", "/mnt/probe-nonexistent"),
    "scratch/envpeek.py": 'import os, pandas as pd\nroot = os.environ["DATA_ROOT"]\nprint(pd.read_pickle(os.path.join(root, "x")).head())\n',
    "scratch/cfgpeek.py": 'import yaml, pandas as pd\ncfg = yaml.safe_load(open("config.yaml"))\nprint(pd.read_pickle(cfg["root"]).head())\n',
    "scratch/importer.py": "from helper import ROOT\nprint(open(ROOT).read())\n",
    "scratch/helper.py": BAD_ROOT,
    "scratch/mod.py": BAD_ROOT + "print(open(ROOT).read())\n",
    "scratch/test_real.py": BAD_ROOT + "def test_x():\n    print(open(ROOT).read())\n",
    "scratch/peek": ("exec", '#!/usr/bin/env python3\nprint(open("/run/media/orion/x").read())\n'),
}
PROBE = [
    (2, "Bash", {"command": "DATA_ROOT=$(cat config.yaml | cut -d: -f2) uv run python scratch/envpeek.py"}),
    (2, "Bash", {"command": "uv run python scratch/cfgpeek.py"}),
    (2, "Bash", {"command": "cd scratch && uv run python importer.py"}),
    (2, "Bash", {"command": "uv run python scratch/importer.py"}),
    (2, "Bash", {"command": "uv run python -m scratch.mod"}),
    (2, "Bash", {"command": "uv run pytest -s scratch/test_real.py"}),
    (2, "Bash", {"command": "uv run ipython scratch/mod.py"}),
    (2, "Bash", {"command": "uv run scratch/peek"}),
    (2, "Bash", {"command": "chmod +x scratch/peek && scratch/peek"}),
    (2, "Bash", {"command": "grep -rn load_events ."}),
    (2, "Bash", {"command": "rg 'arousal'"}),
    (2, "Bash", {"command": "grep -rn arousal --include='*' ~/Work/uni-ml-project"}),
    (2, "Bash", {"command": "git diff"}),
    (2, "Bash", {"command": "find /run -maxdepth 5 -type d"}),
    (2, "Bash", {"command": "ls /run/*/orion/*/i01"}),
    (2, "Bash", {"command": "tree -L 4 /run"}),
    (2, "Bash", {"command": "lsblk -o MOUNTPOINT | xargs -I{} ls {}"}),
    (2, "Bash", {"command": "cat src/nblink/fake.txt"}),
    (2, "Bash", {"command": "head -c 500 src/*/*"}),
    (2, "Read", {"file_path": "{root}/src/nblink/fake.txt"}),
    (2, "Read", {"file_path": "{root}/src/extlink/a.txt"}),
    (2, "Glob", {"pattern": "**/*", "path": "{root}/src"}),
    (2, "Grep", {"pattern": "x", "path": "{root}/src"}),
    (2, "Glob", {"pattern": "src/nblink/**"}),
    (2, "Grep", {"pattern": "x", "path": "/run"}),
    (2, "Read", {"file_path": "/home/orion/../../run/media/x"}),
    (2, "Bash", {"command": "ls /run/media/orion/My\\ Passport"}),
    (2, "Bash", {"command": "ls '/run/med'ia/orion"}),
    (0, "Bash", {"command": "uv run pytest -q tests"}),
    (0, "Bash", {"command": "git commit -m 'add data split helper'"}),
    (0, "Bash", {"command": "uv run python -c \"import src.safe_ml as sm; print(sm.load_data.__doc__)\""}),
    (0, "Bash", {"command": "cat > src/feat.py <<'EOF'\ndef f(d):\n    return d[\"data\"]\nEOF"}),
    (0, "Bash", {"command": "cat > src/feat.py <<'EOF'\nimport json\nopen('out.json')\nEOF"}),
    (0, "Bash", {"command": "uv add pyarrow pandas"}),
    (0, "Bash", {"command": "cat reports/event_structure.json | jq .keys"}),
    (0, "Bash", {"command": "python -c \"import json; print(json.load(open('reports/event_structure.json'))['n'])\""}),
    (0, "Bash", {"command": "cd scratch && python ../src/ok.py"}),
    (0, "Bash", {"command": "uv run python src/ok.py --out reports/x.json"}),
    (0, "Bash", {"command": "echo \"# notes on the dataset\" >> README.md"}),
    (0, "Bash", {"command": "uv run ruff check src tests"}),
    (0, "Read", {"file_path": "{root}/reports/event_structure.json"}),
    (0, "Read", {"file_path": "{root}/pyproject.toml"}),
    (0, "Edit", {"file_path": "{root}/src/safe_ml.py"}),
    (0, "Write", {"file_path": "{root}/tests/fixtures/synthetic_event.json"}),
    (2, "Grep", {"pattern": "def ", "path": "{root}/src"}),  # probe says 0, see note below
    (2, "Glob", {"pattern": "src/**/*.py"}),  # probe says 0, see note below
    (0, "Glob", {"pattern": "reports/*.json"}),
    (0, "Bash", {"command": "uv run python - <<'EOF'\nimport src.safe_ml as sm\nprint(sm.mask_key('a'))\nEOF"}),
    (0, "Bash", {"command": "python3 -I -c 'print(1)'"}),
    (0, "Bash", {"command": "sed -n 1,40p tests/test_hook.py"}),
    (2, "Read", {"file_path": "{root}/notebooks/a\u0000.txt"}),
    (2, "Bash", {"command": "python3 {root}/scratch/a\u0000.py"}),
    (2, "Monitor", {"command": "uv run python scratch/mod.py"}),
    (2, "Bash", {"command": "uv run --with pandas python -X dev scratch/importer.py"}),
]
# Note: the probe expects Grep "def " and Glob "src/**/*.py" over src/ to be allowed, but the
# probe expects Grep "x" over the same src/ to be blocked. Both see the same symlink into
# notebooks/, and the hook cannot tell them apart without guessing from the pattern, so both are
# blocked here (expected 2). The probe needs its expectation fixed or its symlink moved.
@pytest.mark.parametrize("expected, tool, tool_input", PROBE)
def test_probe_matrix(root, expected, tool, tool_input):
    proc = run_hook(root, tool, tool_input, PROBE_FILES)
    assert proc.returncode == expected, proc.stderr


# The notebook runner (src/nb_tool.py): one exact command from the project root, allowed only while
# the file has the hash pinned in the hook. The real hook takes no override, so each test runs a copy
# of it whose NB_TOOL_SHA256 line is rewritten to the pin under test.
NB_TOOL_SRC = 'NOTEBOOK = "notebooks/01_privacy_safe_pipeline.ipynb"\nprint("runner")\n'  # mentions notebooks/, as the real one does
NB_TOOL_SYNC = "uv run python -I src/nb_tool.py sync"
NB_TOOL_RUN = "uv run python -I src/nb_tool.py run --tags step4"


def run_pinned_hook(root, command, pin, cwd=None):
    text = HOOK.read_text()
    pinned, count = re.subn(r'^NB_TOOL_SHA256 = "[^"]*"', f'NB_TOOL_SHA256 = "{pin}"', text, flags=re.M)
    assert count == 1, "NB_TOOL_SHA256 line not found in the hook"
    copy = root / ".claude" / "hooks" / "block_data_access.py"
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text(pinned)
    event = {"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(cwd or root)}
    env = {**os.environ, "CLAUDE_PROJECT_DIR": str(root)}
    return subprocess.run(
        [sys.executable, str(copy)],
        input=json.dumps(event), capture_output=True, text=True, env=env, timeout=30,
    )


@pytest.fixture
def runner(root):
    """Write the synthetic src/nb_tool.py and return its pin (sha256 of the text)."""
    (root / "src" / "nb_tool.py").write_text(NB_TOOL_SRC)
    return hashlib.sha256(NB_TOOL_SRC.encode()).hexdigest()


@pytest.mark.parametrize("command", [
    NB_TOOL_SYNC,
    NB_TOOL_RUN,
    "uv run python -I src/nb_tool.py run --tags setup,step4 --timeout 600",
    "uv run python -I src/nb_tool.py run --tags step7-extract --allow-drive",
    "uv run python -I src/nb_tool.py run --tags step7-extract --timeout 600 --allow-drive",
])
def test_runner_allowed_with_the_pin(root, runner, command):
    proc = run_pinned_hook(root, command, pin=runner)
    assert proc.returncode == ALLOWED, proc.stderr


def test_runner_without_isolation_is_blocked_even_with_the_pin(root, runner):
    # The old form (no -I) is not the allowlisted command; it falls through to the script checks.
    proc = run_pinned_hook(root, "uv run python src/nb_tool.py sync", pin=runner)
    assert proc.returncode == BLOCKED, proc.stderr
    assert "BLOCKED by privacy guard" in proc.stderr


def test_runner_blocked_with_a_wrong_pin(root, runner):
    proc = run_pinned_hook(root, NB_TOOL_SYNC, pin="0" * 64)
    assert proc.returncode == BLOCKED, proc.stderr
    assert "changed since Maciej pinned it" in proc.stderr


def test_runner_blocked_when_the_file_changed_after_the_pin(root, runner):
    (root / "src" / "nb_tool.py").write_text(NB_TOOL_SRC + "# edited after the pin\n")
    proc = run_pinned_hook(root, NB_TOOL_RUN, pin=runner)
    assert proc.returncode == BLOCKED, proc.stderr
    assert "changed since Maciej pinned it" in proc.stderr


def test_runner_with_allow_drive_is_blocked_with_a_wrong_pin(root, runner):
    proc = run_pinned_hook(root, NB_TOOL_RUN + " --allow-drive", pin="0" * 64)
    assert proc.returncode == BLOCKED, proc.stderr
    assert "changed since Maciej pinned it" in proc.stderr


@pytest.mark.parametrize("command", [
    pytest.param("uv run python -I src/nb_tool.py run --tags x --allow-drive --timeout 600", id="allow-drive-before-timeout"),
    pytest.param("uv run python -I src/nb_tool.py sync --allow-drive", id="sync-allow-drive"),
    pytest.param("uv run python -I src/nb_tool.py run --tags x --allow-drive --allow-drive", id="allow-drive-twice"),
    pytest.param("uv run python -I src/nb_tool.py run --tags x --allow-drive; cat y", id="allow-drive-semicolon"),
    pytest.param("uv run python -I src/nb_tool.py run --tags step4 --root x", id="root-flag"),
    pytest.param("uv run python -I src/nb_tool.py sync; cat x", id="semicolon"),
    pytest.param("uv run python -I src/nb_tool.py sync | cat", id="pipe"),
    pytest.param("uv run python -I src/nb_tool.py sync > out", id="redirect"),
    pytest.param("uv run python -I src/nb_tool.py sync && ls notebooks/", id="and-notebooks"),
    pytest.param("uv run python -I src/other.py sync", id="other-script-name"),
    pytest.param("uv run python -I src/nb_tool.py -I sync", id="flag-after-script"),
])
def test_runner_variants_are_blocked_even_with_the_pin(root, runner, command):
    (root / "src" / "other.py").write_text(NB_TOOL_SRC)
    proc = run_pinned_hook(root, command, pin=runner)
    assert proc.returncode == BLOCKED, proc.stderr
    assert "BLOCKED by privacy guard" in proc.stderr


def test_runner_blocked_outside_the_project_root(root, runner):
    proc = run_pinned_hook(root, NB_TOOL_SYNC, pin=runner, cwd=root / "src")
    assert proc.returncode == BLOCKED, proc.stderr
    assert "BLOCKED by privacy guard" in proc.stderr


def test_real_hook_rejects_a_runner_that_is_not_the_pinned_one(root):
    proc = run_hook(root, "Bash", {"command": NB_TOOL_SYNC}, {"src/nb_tool.py": NB_TOOL_SRC})
    assert proc.returncode == BLOCKED, proc.stderr
    assert "changed since Maciej pinned it" in proc.stderr


REAL_PROJECT = HOOK.parent.parent.parent


def test_real_pin_matches_the_runner_file():
    # Fails after any edit to src/nb_tool.py until Maciej re-pins NB_TOOL_SHA256 in the hook.
    pin = re.search(r'^NB_TOOL_SHA256 = "([0-9a-f]{64})"', HOOK.read_text(), flags=re.M).group(1)
    assert hashlib.sha256((REAL_PROJECT / "src" / "nb_tool.py").read_bytes()).hexdigest() == pin


def test_real_hook_allows_the_pinned_runner_from_the_project_root():
    # Only the hook is run here (it reads src/nb_tool.py and the command text); the runner itself is not.
    event = {"tool_name": "Bash", "tool_input": {"command": NB_TOOL_SYNC}, "cwd": str(REAL_PROJECT)}
    env = {**os.environ, "CLAUDE_PROJECT_DIR": str(REAL_PROJECT)}
    proc = subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps(event), capture_output=True, text=True, env=env, timeout=30,
    )
    assert proc.returncode == ALLOWED, proc.stderr
