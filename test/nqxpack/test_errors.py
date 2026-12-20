"""Unit tests for nqxpack error classes."""

from nqxpack._src.errors import (
    NQXPackRegistryWarning,
    MainScopeError,
    SerializationError,
    JaxArraySerializationError,
    FutureVersionError,
)


def test_nqxpack_registry_warning_is_user_warning():
    assert issubclass(NQXPackRegistryWarning, UserWarning)


def test_main_scope_error_message():
    err = MainScopeError("MyClass")
    assert "MyClass" in str(err)
    assert "main scope" in str(err).lower()


def test_serialization_error_message():
    err = SerializationError("MyType", object(), "/path/to/obj")
    msg = str(err)
    assert "MyType" in msg
    assert "/path/to/obj" in msg


def test_jax_array_serialization_error_message():
    import jax.numpy as jnp

    arr = jnp.ones((4, 4))
    err = JaxArraySerializationError(arr, path="/variables/kernel")
    msg = str(err)
    assert "/variables/kernel" in msg
    assert "NumPy" in msg
    assert "shape" in msg
    assert "dtype" in msg


def test_jax_array_serialization_error_no_path():
    import jax.numpy as jnp

    arr = jnp.ones((2, 2))
    err = JaxArraySerializationError(arr, path=None)
    assert "<root>" in str(err)


def test_future_version_error_message():
    err = FutureVersionError(file_version=2.0, max_version=1.3)
    msg = str(err)
    assert "2.0" in msg
    assert "1.3" in msg
    assert "update" in msg.lower()
