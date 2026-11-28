# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""File-format markers shared with PRAYOGA (issue 38, step 1).

The model and property-result files carry a ``format`` marker: ``prayog-sk-model``, ``prayog-tb-model``,
``prayog-modified-model``, ``prayog-continuum-model`` and ``prayog-property-result``. After the project's rename to
PRAYOGA the markers move to ``prayoga-...`` in two steps: first every reader accepts both spellings (SKFitter 1.1.4,
then PRAYOGA's loaders), and SKFitter still WRITES the old one, so files stay readable by older versions; a later
release writes ``prayoga-...`` once every reader in use accepts it.
"""
OLD_PREFIX = "prayog-"
NEW_PREFIX = "prayoga-"
MARKERS = ("prayog-sk-model", "prayog-tb-model", "prayog-modified-model", "prayog-continuum-model",
           "prayog-property-result")


def canonical_format(fmt):
    """The marker as SKFitter compares it: ``prayoga-X`` -> ``prayog-X``; anything else unchanged."""
    if isinstance(fmt, str) and fmt.startswith(NEW_PREFIX):
        return OLD_PREFIX + fmt[len(NEW_PREFIX):]
    return fmt


def new_spelling(fmt):
    """``prayog-X`` -> ``prayoga-X`` (the marker step 2 will write); anything else unchanged."""
    if isinstance(fmt, str) and fmt.startswith(OLD_PREFIX) and not fmt.startswith(NEW_PREFIX):
        return NEW_PREFIX + fmt[len(OLD_PREFIX):]
    return fmt


def is_format(data, marker) -> bool:
    """True if the dict ``data`` carries ``marker`` in either spelling."""
    return isinstance(data, dict) and canonical_format(data.get("format")) == canonical_format(marker)
