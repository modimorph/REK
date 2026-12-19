"""Shared fixture for REK v2 tests: one public dev oracle process per test."""
import pytest

from rek.v2.proto import OracleClient2
from v2util import ORACLE_CMD


@pytest.fixture
def oracle():
    with OracleClient2(ORACLE_CMD) as c:
        yield c
