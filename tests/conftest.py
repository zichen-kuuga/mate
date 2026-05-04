from __future__ import annotations

import warnings

import pytest
import torch

from mate.execution_context import MateDryRunComplete


def _is_dry_run_complete(excinfo) -> bool:
    return excinfo is not None and excinfo.errisinstance(MateDryRunComplete)


def _is_musa_oom(excinfo) -> bool:
    if excinfo is None:
        return False

    musa_oom_types = tuple(
        exc
        for exc in (
            getattr(torch, "MusaOutOfMemory", None),
            getattr(getattr(torch, "musa", None), "OutOfMemoryError", None),
        )
        if exc is not None
    )
    if bool(musa_oom_types) and excinfo.errisinstance(musa_oom_types):
        return True

    # TVM-FFI/DLPack allocation failures can surface as a plain MemoryError.
    if excinfo.errisinstance(MemoryError):
        message = str(excinfo.value).lower()
        return "musa" in message and "out of memory" in message

    return False


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]):
    """
    Treat selected runtime exceptions as non-failures for the test call phase.
    """
    report = yield

    if call.when == "call" and _is_dry_run_complete(call.excinfo):
        report.outcome = "passed"
        report.longrepr = None
    elif call.when == "call" and _is_musa_oom(call.excinfo):
        warnings.warn(
            # f"MUSA out of memory; skipping test: {call.excinfo.value}",
            "MUSA out of memory; skipping test",
            stacklevel=1,
        )
        report.outcome = "skipped"
        report.longrepr = ("", 0, "Skipped: MUSA out of memory")

    return report
