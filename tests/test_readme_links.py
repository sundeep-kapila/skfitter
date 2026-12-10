# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""The README is the PyPI long description: its links must open from pypi.org, so none is relative, and the links
into the repository are pinned to this version's tag (…/blob/v<__version__>/…)."""
import os
import re

import _paths


def test_readme_links_are_absolute_and_pinned():
    from skfitter import __version__
    with open(os.path.join(_paths.ROOT, "README.md"), encoding="utf-8") as f:
        text = f.read()
    links = re.findall(r"\]\(([^)\s]+)\)", text)
    assert links
    relative = [l for l in links if not re.match(r"https?://", l) and not l.startswith("#")]
    assert not relative, f"relative links do not open on PyPI: {relative}"
    repo = [l for l in links if "github.com/sundeep-kapila/skfitter/" in l]
    assert repo and all(f"/blob/v{__version__}/" in l for l in repo), repo
    for l in repo:                                         # the files exist in this version
        rel = l.split(f"/blob/v{__version__}/", 1)[1]
        assert os.path.exists(os.path.join(_paths.ROOT, *rel.split("/"))), rel
