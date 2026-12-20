"""Unit tests for the packing context manager."""

import pytest

from nqxpack._src.contextmgr import (
    PackingContext,
    current_context,
    set_context,
    clear_context,
)


@pytest.fixture(autouse=True)
def clean_context():
    """Ensure each test starts with a clean context."""
    clear_context()
    yield
    clear_context()


# ---------------------------------------------------------------------------
# PackingContext basics
# ---------------------------------------------------------------------------


def test_packing_context_defaults():
    ctx = PackingContext()
    assert ctx.path == ""
    assert ctx.raw_path == ()
    assert ctx.asset_manager is None


def test_packing_context_with_asset_manager():
    from nqxpack._src.lib_v1.asset_lib import InMemoryAssetManager

    am = InMemoryAssetManager()
    ctx = PackingContext(asset_manager=am)
    assert ctx.asset_manager is am


def test_packing_context_path_stack():
    ctx = PackingContext()
    ctx.enter_path("foo")
    assert ctx.path == "foo"
    assert ctx.raw_path == ("foo",)
    ctx.enter_path("bar")
    assert ctx.path == "foo/bar"
    assert ctx.raw_path == ("foo", "bar")
    ctx.exit_path()
    assert ctx.path == "foo"
    assert ctx.raw_path == ("foo",)
    ctx.exit_path()
    assert ctx.path == ""
    assert ctx.raw_path == ()


def test_packing_context_exit_path_empty():
    """Exiting an empty path stack should be a no-op."""
    ctx = PackingContext()
    ctx.exit_path()
    assert ctx.path == ""
    assert ctx.raw_path == ()


def test_packing_context_metadata():
    ctx = PackingContext()
    ctx.set_metadata("key", "value")
    assert ctx.get_metadata("key") == "value"


def test_packing_context_metadata_all():
    ctx = PackingContext()
    ctx.set_metadata("a", 1)
    ctx.set_metadata("b", 2)
    all_meta = ctx.get_metadata()
    assert all_meta["a"] == 1
    assert all_meta["b"] == 2


def test_packing_context_package_versions():
    ctx = PackingContext()
    # package_versions should return a dict (possibly empty)
    assert isinstance(ctx.package_versions, dict)


# ---------------------------------------------------------------------------
# Context management (current_context, set_context, clear_context)
# ---------------------------------------------------------------------------


def test_current_context_creates_default():
    ctx = current_context()
    assert isinstance(ctx, PackingContext)


def test_set_and_clear_context():
    ctx = PackingContext()
    set_context(ctx)
    assert current_context() is ctx
    clear_context()
    # After clear, current_context creates a new one
    assert current_context() is not ctx


def test_context_manager_protocol():
    ctx = PackingContext()
    with ctx:
        assert current_context() is ctx
    # After exiting, context should be cleared
    assert current_context() is not ctx
