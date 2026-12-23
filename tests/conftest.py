import os

import pytest


def forbid_skip(report) -> None:
    """CI sets DIFF_NO_SKIPS: a test that skips there is a check that did not run."""
    if os.environ.get("DIFF_NO_SKIPS") and report.skipped and not hasattr(report, "wasxfail"):
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
        report.outcome = "failed"
        report.longrepr = f"skipped where every check is required: {reason}"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    forbid_skip((yield).get_result())


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    forbid_skip((yield).get_result())  # a module that skips as a whole is reported here, not when a test runs
