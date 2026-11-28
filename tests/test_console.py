# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""S7: the command lines print non-ASCII text (λ, σ, Å, Γ, μ_B) on consoles with a narrow code page (Windows cp1252,
or output redirected to a file there) without UnicodeEncodeError."""
import io
import os
import subprocess
import sys

import pytest

import _paths  # the package from src/
from skfitter._console import utf8_console

TEXT = "λ σ Å Γ μ_B Δ"


def _cp1252():
    return io.TextIOWrapper(io.BytesIO(), encoding="cp1252")


def _run(code):
    env = dict(os.environ, PYTHONIOENCODING="cp1252",
               PYTHONPATH=os.pathsep.join([_paths.SRC] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    return subprocess.run([sys.executable, "-c", code], capture_output=True, env=env)


def test_a_cp1252_stream_cannot_print_the_text():
    with pytest.raises(UnicodeEncodeError):
        _cp1252().write(TEXT)
    p = _run(f"print({TEXT!r})")
    assert p.returncode != 0 and b"UnicodeEncodeError" in p.stderr


def test_utf8_console_switches_cp1252_streams():
    out, err = _cp1252(), _cp1252()
    utf8_console((out, err))
    out.write(TEXT)
    out.flush()
    assert out.buffer.getvalue().decode("utf-8") == TEXT
    assert err.encoding.lower().replace("-", "") == "utf8"


def test_utf8_console_leaves_other_streams_alone():
    s = io.StringIO()
    utf8_console((s,))
    s.write(TEXT)
    assert s.getvalue() == TEXT


def test_redirected_output_of_a_subprocess():
    p = _run(f"from skfitter._console import utf8_console; utf8_console(); print({TEXT!r})")
    assert p.returncode == 0, p.stderr
    assert p.stdout.decode("utf-8").strip() == TEXT


@pytest.mark.parametrize("entry", ["skfitter.cli", "skfitter.model.__main__"])
def test_each_entry_point_sets_up_the_console(entry, monkeypatch):
    out = _cp1252()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", _cp1252())
    import importlib
    mod = importlib.import_module(entry)
    argv = ["params"] if entry == "skfitter.cli" else ["edges", "textbook:mos2", "--mesh", "6"]
    assert mod.main(argv) == 0
    print(TEXT)
    sys.stdout.flush()
    assert TEXT in out.buffer.getvalue().decode("utf-8")
