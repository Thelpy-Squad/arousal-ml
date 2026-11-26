#!/usr/bin/env python3
"""PreToolUse guard: keep Claude away from data rows.

Second line of defence after the deny rules in settings.json. Your own review
of every command is the third. Exit code 2 blocks the tool call and shows the
reason to Claude. Any unexpected error also blocks (fail closed).

Blocked:
  - Read / Edit / Write / NotebookEdit on data/, notebooks/ or data-like files
  - Read / Edit / Write / NotebookEdit / Grep / Glob / MCP arguments on the external
    data drive (a path containing a DATA_ROOT_MARKER, or resolving under /run, /media, /mnt)
  - Grep and Glob anywhere except src/, tests/, reports/ and the docs, and any
    directory they walk that holds a symlink into a blocked path
  - Recursive searches and dumps (grep -r, rg, ag, ack, git grep/diff/show, find,
    tree, du, ls -R) whose targets are outside src/, tests/, reports/, .claude/
    and the scratchpad, or reach a blocked path through a symlink
  - Bash commands that mention data/, notebooks/, data-like file extensions or the
    external data drive, or that touch a blocked path (also through symlinks)
  - Scripts a Bash command runs (python, bash, sh, node, jupyter ..., ./job.py,
    python -m mod, pytest files outside tests/) when the script or a local module
    it imports mentions the above, calls a data reader outside src/ and tests/,
    or cannot be read (missing, unreadable, over 1 MB)
"""
import hashlib
import json
import os
import re
import shlex
import sys

PROJECT = os.path.realpath(os.environ.get("CLAUDE_PROJECT_DIR", os.getcwd()))
# Claude's scratchpad lives here, outside the project.
SCRATCH = os.path.realpath("/tmp/claude-1000")
SRC_DIR = os.path.join(PROJECT, "src")
TESTS_DIR = os.path.join(PROJECT, "tests")
SEARCH_DIRS = tuple(os.path.join(PROJECT, d) for d in ("src", "tests", "reports", ".claude"))

DATA_EXT = r"\.(csv|tsv|parquet|feather|xlsx?|json[l]?|npy|npz|h5|hdf5|pkl|pickle|joblib|sqlite|db|ipynb|arrow|avro|orc)\b"
BLOCKED_DIRS = ("data", "notebooks")
GREP_OK_DIRS = ("src", "tests", "reports", ".claude")
GREP_OK_FILES = ("CLAUDE.md", "README.md")
# reports/*.json are the safe, aggregate-only outputs; tests/ holds synthetic fixtures.
SAFE_PREFIX = os.path.join(PROJECT, "reports") + os.sep
SAFE_JSON = re.compile(r"(reports|tests|\.claude)/(?:[\w*-]+/)*[\w*-]+\.json\b")
# The external data drive (LarField, on My Passport) is mounted under these.
DATA_ROOT_MARKERS = ("/run/media", "/media/", "/mnt/", "LarField", "My Passport")
EXTERNAL_ROOTS = ("/run", "/media", "/mnt")
EXTERNAL_WORD = re.compile(r"(^|[\s'\"=(])/(run|media|mnt)(/|\b)")
MOUNT_TOOLS = re.compile(r"(^|[\s;&|(])(lsblk|findmnt|mount)\b[^|]*\|")
MAX_SCRIPT_BYTES = 1_000_000
SCRIPT_EXT = (".py", ".sh", ".bash")
INTERPRETER = re.compile(r"^(python(3(\.\d+)*)?|pypy3?|ipython|node|perl|Rscript|bash|sh|zsh|dash|ksh|source|\.)$")
INTERP_VALUE_OPTIONS = {"-X", "-W", "-o"}  # interpreter options that take a value
INLINE_CODE_OPTIONS = {"-c", "-e"}         # inline code: covered by the command-text checks
# Words that only wrap the real command: shell keywords, env, uv run, timeout ...
WRAPPER_WORDS = {"uv", "env", "exec", "nohup", "time", "nice", "timeout", "!", "{", "}",
                 "if", "then", "else", "elif", "do", "while", "until"}
# Options of those wrappers that take a separate value (uv run --with x, nice -n 5).
WRAPPER_VALUE_OPTIONS = {"--with", "--python", "-p", "--directory", "--project", "--env-file",
                         "--extra", "--group", "--package", "--index", "-n", "-s", "-k",
                         "--signal", "--kill-after"}
# Modules run with python -m that cannot read data on their own; others must resolve to a file.
KNOWN_MODULES = {"pip", "venv", "ensurepip", "json.tool", "pytest", "ruff", "mypy", "black",
                 "build", "compileall", "py_compile", "site", "sysconfig", "timeit"}
BLOCKED_MODULES = {"http.server", "pdb", "code", "idlelib"}
JUPYTER_EXEC = {"nbconvert", "execute", "run"}
# Data readers: a script outside src/ and tests/ may not call them.
READERS = re.compile(r"\b(read_pickle|pickle\.load|joblib\.load|read_csv|read_parquet|read_feather|"
                     r"read_excel|np\.load|load_data|event_structure_report|label_report|"
                     r"os\.environ|getenv)\b")
IMPORT = re.compile(r"^\s*(?:from\s+([A-Za-z_][\w.]*)\s+import\b|import\s+([A-Za-z_][\w.]*))", re.M)
HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_]\w*)\1")
GREP_R = re.compile(r"-[A-Za-z]*[rR][A-Za-z]*")
LS_R = re.compile(r"-[A-Za-z]*R[A-Za-z]*")
GIT_MSG = re.compile(r"(\s-[a-zA-Z]*m\s*|\s--message[= ]\s*)('[^']*'|\"[^\"]*\"|\S+)")
ASSIGN = re.compile(r"[A-Za-z_]\w*=.*")
NUMBER = re.compile(r"\d+(\.\d+)?[smhd]?")
GLOB_CHARS = re.compile(r"[*?\[{]")
EXPANSION = re.compile(r"[$`*?\[]")
BASH_DIR = re.compile(r"(^|[\s'\"=/(])(data|notebooks)(/|\s|$|['\";)])")
SCRIPT_DIR = re.compile(r"(^|[\s'\"=/(])(data|notebooks)/")
GLOB_DIR = re.compile(r"(^|/)(data|notebooks)(/|$)")
# The notebook runner (src/nb_tool.py) is the one script Bash may run past the checks below: this
# exact command (python -I: no script directory on sys.path) from the project root, while the file
# still has the hash Maciej pinned here.
# --allow-drive: Maciej's decision 2026-11-25, plan item C2.
NB_TOOL_CMD = re.compile(r"uv run python -I src/nb_tool\.py (sync|run --tags [a-z0-9_-]+(,[a-z0-9_-]+)*( --timeout [0-9]+)?( --allow-drive)?)")
NB_TOOL_SHA256 = "2aba4cc9b803b1ac89e3ecb58456451982adaa94d0417315a24f12d3915723fa"  # sha256sum src/nb_tool.py; Maciej re-pins after every change to that file


def block(reason: str) -> None:
    print(f"BLOCKED by privacy guard: {reason}. "
          "Claude must not see data rows; work from reports/*.json instead "
          "and ask Maciej to run code on the real data.", file=sys.stderr)
    sys.exit(2)


def under(path: str, root: str) -> bool:
    return path == root or path.startswith(root + os.sep)


def rel(path: str) -> str:
    full = os.path.realpath(os.path.join(PROJECT, os.path.expanduser(path)))
    return os.path.relpath(full, PROJECT)


def show(full: str) -> str:
    """A path for messages: project-relative inside the project, absolute outside it."""
    return rel(full) if under(full, PROJECT) else full


def under_external(full: str) -> bool:
    return any(under(full, root) for root in EXTERNAL_ROOTS)


def in_search_scope(full: str) -> bool:
    """Recursive searches and dumps may only start here."""
    if any(under(full, d) for d in SEARCH_DIRS):
        return True
    return under(full, SCRATCH) and not under(full, PROJECT)


def write_scope(full: str) -> bool:
    """Heredoc bodies written here are file contents, not data reads."""
    return under(full, SRC_DIR) or under(full, TESTS_DIR) or (under(full, SCRATCH) and not under(full, PROJECT))


def path_is_blocked(path: str) -> bool:
    full = os.path.realpath(os.path.join(PROJECT, os.path.expanduser(path)))
    if (full.startswith(SAFE_PREFIX) or under(full, TESTS_DIR)) and full.endswith(".json"):
        return False
    r = os.path.relpath(full, PROJECT)
    if r.split(os.sep)[0] == ".claude":
        return False  # settings and this hook
    if r.split(os.sep)[0] in BLOCKED_DIRS:
        return True
    return re.search(DATA_EXT, full, re.IGNORECASE) is not None


def find_marker(text: str):
    low = text.lower()
    return next((m for m in DATA_ROOT_MARKERS if m.lower() in low), None)


def external_path_problem(tool: str, path: str):
    marker = find_marker(path)
    if marker:
        return f"{tool} path contains external data root marker '{marker}'"
    full = os.path.realpath(os.path.join(PROJECT, os.path.expanduser(path)))
    for root in EXTERNAL_ROOTS:
        if under(full, root):
            return f"{tool} path resolves under external mount {root}"
    return None


def has_data_ext(text: str) -> bool:
    return re.search(DATA_EXT, SAFE_JSON.sub("", text), re.IGNORECASE) is not None


def static_prefix(pattern: str) -> str:
    """The part of a glob pattern before its first wildcard segment."""
    parts = []
    for seg in pattern.split("/"):
        if GLOB_CHARS.search(seg):
            break
        parts.append(seg)
    return "/".join(parts)


def tree_escapes(root: str):
    """First symlink under root (walked without following links) that points at a blocked path."""
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            full = os.path.join(dirpath, name)
            if os.path.islink(full):
                target = os.path.realpath(full)
                if path_is_blocked(target) or under_external(target):
                    return rel(full)
    return None


def tokenize(cmd: str):
    """Shell-like words and operators; quoted text stays one word. ValueError if unbalanced."""
    lex = shlex.shlex(cmd.replace("\n", " ; "), posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    lex.commenters = ""
    return list(lex)


def is_separator(tok: str) -> bool:
    chars = set(tok)
    return chars <= set("();|&<>") and bool(chars & set("();|&"))


def segments(tokens):
    """Split on shell operators; yield (words of one simple command, follows a pipe)."""
    current, after_pipe = [], False
    for tok in tokens:
        if is_separator(tok):
            yield current, after_pipe
            current, after_pipe = [], tok in ("|", "|&")
        else:
            current.append(tok)
    yield current, after_pipe


def program_argv(words):
    """Skip wrappers (VAR=x, env, uv run, timeout 5, nice -n 1 ...) and return argv."""
    i, wrapped = 0, False
    while i < len(words):
        tok = words[i]
        if ASSIGN.fullmatch(tok) or tok in WRAPPER_WORDS or (tok == "run" and i and words[i - 1] == "uv"):
            wrapped = True
            i += 1
        elif wrapped and tok.startswith("-"):
            i += 2 if tok in WRAPPER_VALUE_OPTIONS else 1
        elif wrapped and NUMBER.fullmatch(tok):
            i += 1
        else:
            break
    return words[i:]


def clean_path(word: str) -> str:
    """The path part of a word: strips --opt= prefixes and pytest ::node ids."""
    w = word.split("=", 1)[1] if word.startswith("-") and "=" in word else word
    return w.split("::", 1)[0]


def is_path_like(word: str, cwd: str) -> bool:
    if not word or re.search(r"\s", word):
        return False
    w = clean_path(word)
    return "/" in w or os.path.exists(os.path.join(cwd, os.path.expanduser(w)))


def word_problem(word: str, cwd: str):
    """A path-like word of a command must not reach a blocked path (symlinks included)."""
    if not is_path_like(word, cwd):
        return None
    w = clean_path(word)
    glob = bool(GLOB_CHARS.search(w))
    prefix = static_prefix(w) if glob else w
    cwd_real = os.path.realpath(cwd)
    if glob and not prefix and (cwd_real == PROJECT or not in_search_scope(cwd_real)):
        return f"glob {word} could match data/ or notebooks/ under {rel(cwd)}"
    full = os.path.realpath(os.path.join(cwd, os.path.expanduser(prefix or ".")))
    if under_external(full) or path_is_blocked(full):
        return f"command touches {rel(full)}"
    if glob and os.path.isdir(full):
        leak = tree_escapes(full)
        if leak:
            return f"glob {word} would follow a symlink into a blocked path ({leak})"
    return None


def grep_targets(args, cwd):
    has_pattern_opt = any(a in ("-e", "-f", "--regexp", "--file") or a.startswith(("--regexp=", "--file="))
                          for a in args)
    words = [a for a in args if not a.startswith("-")]
    if not has_pattern_opt and words:
        words = words[1:]  # the first word is the pattern
    return [a for a in words if is_path_like(a, cwd)]


def git_targets(args, cwd):
    if "--" in args:
        i = args.index("--")
        return args[i + 1:] + [a for a in args[:i] if not a.startswith("-") and is_path_like(a, cwd)]
    return [a for a in args if not a.startswith("-") and is_path_like(a, cwd)]


def search_problem(argv, cwd):
    """Recursive searches and full dumps: every target must sit in search scope, with no symlink out."""
    name = os.path.basename(argv[0])
    args = argv[1:]
    label, recursive, targets = None, False, []
    if name == "git" and args:
        sub, rest = args[0], args[1:]
        if sub == "grep":
            label, recursive, targets = "git grep", True, grep_targets(rest, cwd)
        elif sub in ("diff", "show"):
            label, recursive, targets = f"git {sub}", True, git_targets(rest, cwd)
        elif sub == "log" and any(a in ("-p", "--patch") for a in rest):
            label, recursive, targets = "git log -p", True, git_targets(rest, cwd)
    elif name in ("grep", "egrep", "fgrep"):
        label = name
        recursive = any(GREP_R.fullmatch(a) or a in ("--recursive", "--dereference-recursive",
                                                      "--directories=recurse") for a in args)
        targets = grep_targets(args, cwd)
    elif name in ("rg", "ag", "ack"):
        label, recursive, targets = name, True, grep_targets(args, cwd)
    elif name == "find":
        label, recursive = "find", True
        for a in args:
            if a.startswith(("-", "(", "!")):
                break
            targets.append(a)
    elif name in ("tree", "du"):
        label, recursive = name, True
        targets = [a for a in args if not a.startswith("-") and is_path_like(a, cwd)]
    elif name == "ls":
        label = "ls -R"
        recursive = any(LS_R.fullmatch(a) or a == "--recursive" for a in args)
        targets = [a for a in args if not a.startswith("-") and is_path_like(a, cwd)]
    if not recursive:
        return None
    for target in targets or ["."]:  # no path argument means the working directory
        full = os.path.realpath(os.path.join(cwd, os.path.expanduser(clean_path(target))))
        if not in_search_scope(full):
            return f"{label} reaches {show(full)}, outside src/, tests/, reports/, .claude/ and the scratchpad"
        if under_external(full) or path_is_blocked(full):
            return f"{label} reaches {rel(full)}"
        if os.path.isdir(full):
            leak = tree_escapes(full)
            if leak:
                return f"{label} would follow a symlink into a blocked path ({leak})"
    return None


def local_file(word: str, cwd: str):
    full = os.path.realpath(os.path.join(cwd, os.path.expanduser(word)))
    if (under(full, PROJECT) or under(full, SCRATCH)) and os.path.isfile(full):
        return full
    return None


def imported_modules(text: str):
    for m in IMPORT.finditer(text):
        yield m.group(1) or m.group(2)


def script_text_problem(name, text, cwd, exempt, follow, here):
    """Rules for the text of a script: markers, data dirs, data files, readers, local imports."""
    marker = find_marker(text)
    if marker:
        return f"script {name} contains external data root marker '{marker}'"
    if SCRIPT_DIR.search(text):
        return f"script {name} refers to data/ or notebooks/"
    if has_data_ext(text):
        return f"script {name} mentions a data-like file"
    if not exempt:
        reader = READERS.search(text)
        if reader:
            return f"script {name} calls {reader.group(0)}, a data reader outside src/ and tests/"
    if follow:  # one level of local imports; library code under src/ and tests/ is not followed
        for mod in imported_modules(text):
            for base in dict.fromkeys([here, cwd]):
                cand = os.path.realpath(os.path.join(base, mod.replace(".", "/") + ".py"))
                if not os.path.isfile(cand) or under(cand, SRC_DIR) or under(cand, TESTS_DIR):
                    continue
                if path_is_blocked(cand):
                    return f"script {name} imports {rel(cand)}"
                try:
                    if os.path.getsize(cand) > MAX_SCRIPT_BYTES:
                        return f"script {name} imports {mod}, which is larger than 1 MB"
                    with open(cand, "rb") as fh:
                        sub = fh.read().decode("utf-8", errors="replace")
                except OSError:
                    return f"script {name} imports {mod}, which cannot be read"
                reason = script_text_problem(f"{name} -> {mod}", sub, cwd, False, False, os.path.dirname(cand))
                if reason:
                    return reason
    return None


def script_problem(arg: str, cwd: str):
    """Reason to block the script a command runs, or None if it is safe to run."""
    path = os.path.realpath(os.path.join(cwd, os.path.expanduser(arg)))
    if path_is_blocked(path):
        return f"script {arg} points at {rel(path)}"
    try:
        if os.path.getsize(path) > MAX_SCRIPT_BYTES:
            return f"script {arg} is larger than 1 MB, cannot inspect it"
        with open(path, "rb") as fh:
            text = fh.read().decode("utf-8", errors="replace")
    except (OSError, ValueError):
        return f"cannot inspect script {arg} (missing or unreadable)"
    exempt = under(path, SRC_DIR) or under(path, TESTS_DIR)
    return script_text_problem(arg, text, cwd, exempt, True, os.path.dirname(path))


PYTEST_SKIP_DIRS = {"venv", "build", "dist", "node_modules", "_darcs", "CVS"}


def scan_tests_in(directory: str, cwd: str):
    """Every test file and conftest.py under a directory, except tests/ (exempt), as pytest would collect them."""
    for dirpath, dirnames, filenames in os.walk(directory):
        dirnames[:] = [d for d in dirnames
                       if not d.startswith(".") and d not in PYTEST_SKIP_DIRS
                       and not under(os.path.realpath(os.path.join(dirpath, d)), TESTS_DIR)]
        if under(os.path.realpath(dirpath), TESTS_DIR):
            continue
        for name in sorted(filenames):
            if name == "conftest.py" or (name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))):
                reason = script_problem(os.path.join(dirpath, name), cwd)
                if reason:
                    return reason
    return None


def pytest_problem(args, cwd: str):
    """pytest is exempt only for files under tests/; anything else pytest would collect is scanned."""
    paths = [clean_path(a) for a in args if not a.startswith("-") and is_path_like(a, cwd)]
    if not paths:
        return scan_tests_in(os.path.realpath(cwd), cwd)
    for p in paths:
        full = os.path.realpath(os.path.join(cwd, os.path.expanduser(p)))
        if under(full, TESTS_DIR):
            continue
        if os.path.isdir(full):
            reason = scan_tests_in(full, cwd)
        else:
            reason = script_problem(full, cwd)
            beside = os.path.join(os.path.dirname(full), "conftest.py")
            if reason is None and os.path.isfile(beside):
                reason = script_problem(beside, cwd)
        if reason:
            return reason
    return None


def module_problem(after_m, cwd: str):
    mod, extra = after_m[0], after_m[1:]
    if mod == "pytest":
        return pytest_problem(extra, cwd)
    if mod in BLOCKED_MODULES:
        return f"python -m {mod} is not allowed (it can serve or read files)"
    for arg in extra:
        if arg.endswith(SCRIPT_EXT):
            reason = script_problem(arg, cwd)
            if reason:
                return reason
    base = mod.replace(".", "/")
    for cand in (base + ".py", base + "/__main__.py"):
        full = os.path.join(cwd, cand)
        if os.path.isfile(full):
            return script_problem(full, cwd)
    if mod in KNOWN_MODULES:
        return None
    return f"cannot inspect python -m {mod} (no such module beside the working directory)"


def interpreter_problem(args, piped: bool, cwd: str):
    i = 0
    while i < len(args) and args[i].startswith("-") and args[i] != "-":
        if args[i] in INLINE_CODE_OPTIONS:
            return None
        if args[i] == "-m":
            return module_problem(args[i + 1:], cwd) if i + 1 < len(args) else None
        i += 2 if args[i] in INTERP_VALUE_OPTIONS else 1
    rest = args[i:]
    if piped and (not rest or rest[0] == "-"):
        return "interpreter reads a script from a pipe, cannot inspect it"
    scripts = [a for a in rest if a.endswith(SCRIPT_EXT)]
    if rest and rest[0] not in scripts:
        first = rest[0]
        if EXPANSION.search(first):
            return f"cannot inspect script {first} (variable or glob in path)"
        if os.path.isfile(os.path.join(cwd, os.path.expanduser(first))):
            scripts.insert(0, first)  # extensionless file the interpreter runs
    for arg in scripts:
        reason = script_problem(arg, cwd)
        if reason:
            return reason
    return None


def jupyter_problem(args):
    first = next((a for a in args if not a.startswith("-")), "")
    if first in JUPYTER_EXEC:
        return f"jupyter {first} executes notebooks, not allowed"
    return None


def command_problem(words, piped: bool, cwd: str):
    argv = program_argv(words)
    if not argv:
        return None
    for word in argv:
        reason = word_problem(word, cwd)
        if reason:
            return reason
    reason = search_problem(argv, cwd)
    if reason:
        return reason
    name = os.path.basename(argv[0])
    if name == "pytest":
        return pytest_problem(argv[1:], cwd)
    if name == "jupyter":
        return jupyter_problem(argv[1:])
    local = local_file(argv[0], cwd)
    if local:  # run directly, e.g. ./job.py or scratch/peek
        return script_problem(local, cwd)
    if INTERPRETER.match(name):
        return interpreter_problem(argv[1:], piped, cwd)
    return None


def strip_git_messages(text: str) -> str:
    """Commit messages are text, not paths: drop -m values of git commit before the data checks."""
    if re.search(r"\bgit\s+commit\b", text):
        return GIT_MSG.sub(" ", text)
    return text


def heredoc_start(line: str):
    """The match of a real heredoc operator (not one inside quotes), or None."""
    for m in HEREDOC.finditer(line):
        before = line[:m.start()]
        if before.count("'") % 2 == 0 and before.count('"') % 2 == 0:
            return m
    return None


def heredoc_argv(line: str):
    """argv of the simple command on this line that carries the heredoc operator."""
    try:
        tokens = tokenize(line)
    except ValueError:
        return []
    for words, _piped in segments(tokens):
        if any(w.startswith("<<") for w in words):
            return program_argv(words)
    return []


def heredoc_is_write(line: str, cwd: str) -> bool:
    """cat/tee writing only into src/, tests/ or the scratchpad: the body is file content."""
    argv = heredoc_argv(line)
    if not argv or os.path.basename(argv[0]) not in ("cat", "tee"):
        return False
    args = argv[1:]
    args = args[:next((k for k, a in enumerate(args) if a.startswith("<<")), len(args))]
    if os.path.basename(argv[0]) == "tee":
        targets = [a for a in args if not a.startswith("-")]
    else:
        targets = [args[k + 1] for k, a in enumerate(args[:-1]) if a in (">", ">>")]
    if not targets:
        return False
    return all(write_scope(os.path.realpath(os.path.join(cwd, os.path.expanduser(t)))) for t in targets)


def split_heredocs(cmd: str, cwd: str):
    """Return (header text without bodies, text without write-only bodies, [(header, body, is_write)])."""
    lines = cmd.split("\n")
    header, kept, bodies = [], [], []
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        header.append(line)
        kept.append(line)
        m = heredoc_start(line)
        if m is None:
            continue
        delim, strip_tabs = m.group(2), "<<-" in m.group(0)
        j = i
        while j < len(lines) and (lines[j].strip() if strip_tabs else lines[j]) != delim:
            j += 1
        end = min(j + 1, len(lines))
        write = heredoc_is_write(line, cwd)
        if not write:
            kept.extend(lines[i:end])
        bodies.append((line, "\n".join(lines[i:j]), write))
        i = end
    return "\n".join(header), "\n".join(kept), bodies


def cd_target(argv, current: str):
    """(new working directory, None) or (None, reason) when cd enters a blocked path."""
    target = argv[1] if len(argv) > 1 and not argv[1].startswith("-") else "~"
    full = os.path.realpath(os.path.join(current, os.path.expanduser(target)))
    if under_external(full) or path_is_blocked(full):
        return None, f"cd into {rel(full)}"
    return full, None


def nb_tool_pinned() -> bool:
    try:
        with open(os.path.join(PROJECT, "src", "nb_tool.py"), "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest() == NB_TOOL_SHA256
    except OSError:
        return False


def bash_problem(cmd: str, cwd: str):
    if NB_TOOL_CMD.fullmatch(cmd.strip()) and os.path.realpath(cwd) == PROJECT:
        if nb_tool_pinned():
            return None
        return "src/nb_tool.py changed since Maciej pinned it; ask him to re-pin NB_TOOL_SHA256"
    marker = find_marker(cmd)
    if marker:
        return f"Bash command contains external data root marker '{marker}'"
    if EXTERNAL_WORD.search(cmd):
        return "Bash command names /run, /media or /mnt (external data drive)"
    if MOUNT_TOOLS.search(cmd):
        return "lsblk/findmnt/mount piped into another command (external drive discovery)"
    header, kept, bodies = split_heredocs(cmd, cwd)
    checked = strip_git_messages(kept)
    if BASH_DIR.search(checked):
        return "Bash command touches data/ or notebooks/"
    if has_data_ext(checked):
        return "Bash command mentions a data-like file"
    try:
        tokens = tokenize(header)
    except ValueError:
        return "unparseable command (unbalanced quotes), cannot check what it runs"
    current = cwd
    for words, piped in segments(tokens):
        argv = program_argv(words)
        if argv and os.path.basename(argv[0]) == "cd":
            current, reason = cd_target(argv, current)
            if reason:
                return reason
            continue
        reason = command_problem(words, piped, current)
        if reason:
            return reason
    for line, body, write in bodies:
        if write:
            continue
        argv = heredoc_argv(line)
        if argv and INTERPRETER.match(os.path.basename(argv[0])):
            reason = script_text_problem("<heredoc>", body, current, False, True, current)
            if reason:
                return reason
    return None


def string_values(value):
    """Every string inside a (nested) tool input."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from string_values(v)
    elif isinstance(value, list):
        for v in value:
            yield from string_values(v)


def mcp_problem(inp):
    """MCP tools are opaque: block any local path they are given that the guard would block."""
    for text in string_values(inp):
        if not text.startswith(("/", "./", "~")):
            continue
        marker = find_marker(text)
        if marker:
            return f"MCP tool argument contains external data root marker '{marker}'"
        reason = external_path_problem("MCP tool", text)
        if reason:
            return reason
        if path_is_blocked(text):
            return f"MCP tool argument points at {rel(text)}"
    return None


def main() -> None:
    event = json.load(sys.stdin)
    tool = event.get("tool_name", "")
    inp = event.get("tool_input", {}) or {}
    cwd = event.get("cwd") or PROJECT

    if tool in ("Read", "Edit", "Write", "NotebookEdit"):
        path = inp.get("file_path") or inp.get("notebook_path") or ""
        if path:
            reason = external_path_problem(tool, path)
            if reason:
                block(reason)
            if path_is_blocked(path):
                block(f"{tool} on {rel(path)}")

    elif tool == "Grep":
        path = inp.get("path") or "."
        reason = external_path_problem(tool, path)
        if reason:
            block(reason)
        r = rel(path)
        top = r.split(os.sep)[0]
        if r == "." or not (top in GREP_OK_DIRS or r in GREP_OK_FILES):
            block(f"Grep in '{r}' (allowed only in {', '.join(GREP_OK_DIRS)})")
        if path_is_blocked(path):
            block(f"Grep on {r}")
        full = os.path.realpath(os.path.join(PROJECT, os.path.expanduser(path)))
        leak = tree_escapes(full) if os.path.isdir(full) else None
        if leak:
            block(f"Grep would follow a symlink into a blocked path ({leak})")

    elif tool == "Glob":
        pattern = inp.get("pattern") or ""
        marker = find_marker(pattern)
        if marker:
            block(f"Glob pattern contains external data root marker '{marker}'")
        root = os.path.join(inp.get("path") or ".", static_prefix(pattern) or ".")
        reason = external_path_problem(tool, root)
        if reason:
            block(reason)
        if GLOB_DIR.search(pattern) or has_data_ext(pattern):
            block(f"Glob pattern '{pattern}' names data/, notebooks/ or a data-like file")
        r = rel(root)
        top = r.split(os.sep)[0]
        if r == "." or not (top in GREP_OK_DIRS or r in GREP_OK_FILES):
            block(f"Glob in '{r}' (allowed only in {', '.join(GREP_OK_DIRS)})")
        if path_is_blocked(root):
            block(f"Glob on {r}")
        full = os.path.realpath(os.path.join(PROJECT, os.path.expanduser(root)))
        leak = tree_escapes(full) if os.path.isdir(full) else None
        if leak:
            block(f"Glob would follow a symlink into a blocked path ({leak})")

    elif tool in ("Bash", "Monitor"):
        reason = bash_problem(inp.get("command") or "", cwd)
        if reason:
            block(reason)

    elif tool.startswith("mcp__"):
        reason = mcp_problem(inp)
        if reason:
            block(reason)

    sys.exit(0)


def guarded_main() -> None:
    """Fail closed: any unexpected error blocks the tool call (SystemExit passes through)."""
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - the guard must never fail open
        block(f"guard error: {type(exc).__name__}")


if __name__ == "__main__":
    guarded_main()
