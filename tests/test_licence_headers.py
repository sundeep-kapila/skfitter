# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""Licence: SKFitter is AGPL-3.0-or-later, copyright Indian Institute of Technology, Bombay (1.1.4). Every Python
file carries the SPDX identifier and the copyright line (tools/licence_headers.py); the WannierBerri bridge stays
GPL-2.0-or-later; the package metadata and the README say the same."""
import importlib.util
import os

import _paths

HOLDER = "Indian Institute of Technology, Bombay"


def _tool():
    spec = importlib.util.spec_from_file_location("licence_headers",
                                                  os.path.join(_paths.ROOT, "tools", "licence_headers.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_python_file_has_the_header():
    tool = _tool()
    files = list(tool.python_files())
    assert len(files) > 100 and any(f.endswith("wb_bridge.py") for f in files)
    missing = []
    for rel in files:
        with open(os.path.join(_paths.ROOT, rel), encoding="utf-8") as f:
            lines = f.read().splitlines()
        if not tool.has_header(lines, rel):
            missing.append(rel)
    assert not missing, "run python tools/licence_headers.py: " + ", ".join(missing)


def test_header_text():
    tool = _tool()
    assert tool.header("src/skfitter/core.py") == ["# SPDX-License-Identifier: AGPL-3.0-or-later",
                                                   f"# Copyright (C) 2026 {HOLDER}"]
    with open(os.path.join(_paths.ROOT, "src", "skfitter", "external", "wb_bridge.py"), encoding="utf-8") as f:
        assert f.readline().strip() == "# SPDX-License-Identifier: GPL-2.0-or-later"
    lines = ["#!/usr/bin/env python3", "# -*- coding: utf-8 -*-", '"""doc"""']
    assert tool.add_header(lines, "x.py")[2:4] == tool.header("x.py")          # after #! and the coding line


def test_metadata_and_readme():
    with open(os.path.join(_paths.ROOT, "pyproject.toml"), encoding="utf-8") as f:
        assert 'license = "AGPL-3.0-or-later"' in f.read()
    with open(os.path.join(_paths.ROOT, "README.md"), encoding="utf-8") as f:
        text = f.read()
    assert "AGPL-3.0-or-later" in text and HOLDER in text and "AGPL-3.0-only" not in text
