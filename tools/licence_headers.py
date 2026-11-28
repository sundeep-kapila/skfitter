# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""Licence headers of SKFitter's Python files: an SPDX identifier and the copyright line, first in every file (after
a #! line and a coding line). The WannierBerri bridge (src/skfitter/external/wb_bridge.py) is a separate GPL-2.0-or-later program and
keeps its own identifier.

    python tools/licence_headers.py           # add the headers where they are missing
    python tools/licence_headers.py --check   # list the files without them (exit 1), change nothing
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDERS = ("src", "tests", "paper", "tools")
SPDX = "AGPL-3.0-or-later"
COPYRIGHT = "Copyright (C) 2026 Indian Institute of Technology, Bombay"   # first year: the first public release
OWN_LICENCE = {os.path.join("src", "skfitter", "external", "wb_bridge.py"): "GPL-2.0-or-later"}


def python_files(root=ROOT):
    for folder in FOLDERS:
        for dirpath, dirnames, files in os.walk(os.path.join(root, folder)):
            rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
            dirnames[:] = [d for d in dirnames if d != "__pycache__" and not d.startswith(".")
                           and f"{rel_dir}/{d}" not in ("tests/data", "tests/baselines")]   # data, CC BY 4.0
            for fn in sorted(files):
                if fn.endswith(".py"):
                    yield os.path.relpath(os.path.join(dirpath, fn), root)


def header(rel):
    return [f"# SPDX-License-Identifier: {OWN_LICENCE.get(rel, SPDX)}", f"# {COPYRIGHT}"]


def _start(lines):
    """Where the header goes: after a #! line and a coding line (both must stay first)."""
    i = 1 if lines and lines[0].startswith("#!") else 0
    if len(lines) > i and lines[i].startswith("#") and "coding" in lines[i]:
        i += 1
    return i


def has_header(lines, rel):
    body = lines[_start(lines):]
    want = header(rel)
    if rel in OWN_LICENCE:          # the bridge: its identifier first, the copyright line among its first comments
        return bool(body) and body[0] == want[0] and want[1] in body[:4]
    return body[:2] == want


def add_header(lines, rel):
    if has_header(lines, rel):
        return lines
    start = _start(lines)
    if rel in OWN_LICENCE and lines[start:start + 1] == [header(rel)[0]]:
        return lines[:start + 1] + [header(rel)[1]] + lines[start + 1:]
    return lines[:start] + header(rel) + lines[start:]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    check = "--check" in argv
    missing = []
    for rel in python_files():
        path = os.path.join(ROOT, rel)
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
        nl = "\r\n" if "\r\n" in text else "\n"
        lines = text.split(nl)
        if has_header(lines, rel):
            continue
        missing.append(rel)
        if not check:
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(nl.join(add_header(lines, rel)))
    for rel in missing:
        print(("missing: " if check else "added: ") + rel)
    return 1 if (check and missing) else 0


if __name__ == "__main__":
    sys.exit(main())
