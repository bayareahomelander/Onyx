"""basic tests for Onyx."""

import importlib
import sys

import pytest

import onyx  # imported first, so a test can swap the module out and restore it

RUST_EXPORTS = ["GrammarConstraint", "validate_json_output", "validate_json_schema"]
PROTOTYPE_EXPORTS = ["hello", "version", "validate_grammar", "validate_regex_oneshot",
                     "RegexValidator"]


def test_import():
    """test that onyx can be imported."""
    assert onyx.__version__ == "0.1.0"


def test_package_exports_the_rust_grammar_api():
    """test that the grammar engine API is re-exported, without the old prototypes."""
    rust = pytest.importorskip("onyx._rust")

    assert onyx.RUST_AVAILABLE is True
    assert onyx.__all__ == ["RUST_AVAILABLE", "__version__", *RUST_EXPORTS]
    for name in RUST_EXPORTS:
        assert getattr(onyx, name) is getattr(rust, name)
    for name in PROTOTYPE_EXPORTS:
        assert not hasattr(onyx, name) and not hasattr(rust, name)
    onyx.validate_json_schema('{"type": "integer"}')
    assert onyx.validate_json_output('{"type": "integer"}', " 7 ") == "7"
    with pytest.raises(ValueError):
        onyx.validate_json_output('{"type": "integer"}', '"seven"')


def test_package_imports_without_the_rust_extension(monkeypatch):
    """test that a missing extension disables, rather than breaks, the package."""
    monkeypatch.setitem(sys.modules, "onyx._rust", None)
    monkeypatch.delitem(sys.modules, "onyx")
    fallback = importlib.import_module("onyx")

    assert fallback.RUST_AVAILABLE is False
    assert fallback.__all__ == ["RUST_AVAILABLE", "__version__"]
    assert not any(hasattr(fallback, name) for name in RUST_EXPORTS)
