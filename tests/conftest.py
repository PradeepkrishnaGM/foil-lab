"""Shared pytest configuration.

Tests marked ``xfoil`` run the external XFOIL program and are skipped when either
``xfoil`` or ``xvfb-run`` is not on the PATH (XFOIL 6.99 as packaged for Fedora
must run with graphics enabled, so it is started under a virtual X server).

Tests marked ``timing`` measure wall-clock time and are only meaningful on an idle
machine. They run when they are the only tests collected (for example
``pytest tests/test_notebook.py``) and are skipped, with a reason, in any larger run.
"""

from __future__ import annotations

import shutil

import pytest

_XFOIL_MISSING = [name for name in ("xfoil", "xvfb-run") if shutil.which(name) is None]


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip ``xfoil`` tests without the external tools, and ``timing`` tests in mixed runs."""
    if any("timing" not in item.keywords for item in items):
        skip_timing = pytest.mark.skip(
            reason="timing test: run it on its own, e.g. pytest tests/test_notebook.py")
        for item in items:
            if "timing" in item.keywords:
                item.add_marker(skip_timing)
    if not _XFOIL_MISSING:
        return
    skip = pytest.mark.skip(reason=f"not found on PATH: {', '.join(_XFOIL_MISSING)}")
    for item in items:
        if "xfoil" in item.keywords:
            item.add_marker(skip)
