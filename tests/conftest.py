from __future__ import annotations

import pytest

from mate.execution_context import MateDryRunComplete


def _is_dry_run_complete(excinfo) -> bool:
    return excinfo is not None and excinfo.errisinstance(MateDryRunComplete)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]):
    """
    Treat MateDryRunComplete as a successful dry-run exit for the test call phase.
    """
    report = yield

    if call.when == "call" and _is_dry_run_complete(call.excinfo):
        report.outcome = "passed"
        report.longrepr = None

    return report
