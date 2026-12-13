"""Tests that reach ABC-Sim skip, instead of failing, on a checkout where ABC has not been fetched yet."""

from __future__ import annotations

import pytest
from abc_rl.upstream import UpstreamError, abc_root


def _skip_without_abc(error: UpstreamError) -> None:
    try:
        abc_root()
    except UpstreamError:
        pytest.skip(f"ABC is not fetched (python pipeline/fetch_abc.py --root .abc): {error}")
    raise error


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item):
    try:
        return (yield)
    except UpstreamError as error:
        _skip_without_abc(error)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item):
    try:
        return (yield)
    except UpstreamError as error:
        _skip_without_abc(error)
