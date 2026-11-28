# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""Console set-up shared by SKFitter's command-line entry points."""
import sys


def utf8_console(streams=None):
    """Print Γ, σ, Å, λ, μ_B ... on consoles whose code page lacks them (Windows cp1252, or output redirected to a file
    there): stdout / stderr are switched to UTF-8, with '?' for anything even UTF-8 cannot write. Streams that cannot
    be reconfigured (pytest's capture, StringIO) are left alone."""
    for stream in (sys.stdout, sys.stderr) if streams is None else streams:
        enc = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if enc != "utf8" and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass
