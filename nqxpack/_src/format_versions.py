"""
Format version constants for the NQXPack serialization format.

Each component of the format has its own version number, tracked independently
so that changes to one component don't require bumping others. When loading a
file, each component's version is checked against the corresponding constant
to determine compatibility.

Attributes:
    FORMAT_VERSION: Overall file format version (currently 1.3).
    LIB_VERSION: Core serialization library format version (currently 1.1).
    REGISTRY_VERSION: Registry/plugin system format version (currently 1.2).
    METADATA_VERSION: Metadata block format version (currently 1.1).
"""

FORMAT_VERSION = 1.3
"""Overall NQXPack file format version."""

LIB_VERSION = 1.1
"""Core serialization library (lib_v1) format version."""

REGISTRY_VERSION = 1.2
"""Registry/plugin system format version."""

METADATA_VERSION = 1.1
"""Metadata block format version."""
