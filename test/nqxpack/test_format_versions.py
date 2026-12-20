"""Unit tests for format version constants and version parsing utilities."""

import pytest

from nqxpack._src.format_versions import (
    FORMAT_VERSION,
    LIB_VERSION,
    REGISTRY_VERSION,
    METADATA_VERSION,
)
from nqxpack._src.version_utils import parse_version


# ---------------------------------------------------------------------------
# Format version constants
# ---------------------------------------------------------------------------


def test_format_versions_are_tuples():
    """All format version constants should be float-like version numbers."""
    for version in (FORMAT_VERSION, LIB_VERSION, REGISTRY_VERSION, METADATA_VERSION):
        assert isinstance(version, float)
        assert version > 0


def test_format_version_is_newer_than_component_versions():
    """The overall format version should be >= each component version."""
    assert FORMAT_VERSION >= LIB_VERSION
    assert FORMAT_VERSION >= REGISTRY_VERSION
    assert FORMAT_VERSION >= METADATA_VERSION


# ---------------------------------------------------------------------------
# parse_version
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("input_version", "expected"),
    [
        ("1.2.3", (1, 2, 3)),
        ("1.2", (1, 2, 0)),
        ("1", (1, 0, 0)),
        ("1.2.3rc1", (1, 2, 3)),
        ("1.2.3a1", (1, 2, 3)),
        ("1.2.3.dev4", (1, 2, 3)),
        ("", (0, 0, 0)),
        ("0.0.0", (0, 0, 0)),
        ("10.20.30", (10, 20, 30)),
        ((1, 2, 3), (1, 2, 3)),
        ((0, 0, 0), (0, 0, 0)),
    ],
)
def test_parse_version(input_version, expected):
    assert parse_version(input_version) == expected


def test_parse_version_tuple_passthrough():
    """Tuple inputs should be returned unchanged."""
    assert parse_version((3, 14, 0)) == (3, 14, 0)


def test_parse_version_invalid_type():
    """Non-string, non-tuple inputs should return (0, 0, 0)."""
    assert parse_version(123) == (0, 0, 0)
    assert parse_version(None) == (0, 0, 0)
    assert parse_version([1, 2, 3]) == (0, 0, 0)
