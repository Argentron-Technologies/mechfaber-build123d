"""The interface has no kernel of its own and takes whichever adapter is installed. No kernel is needed here."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType

import pytest

import mechfaber_cad_kernel
from mechfaber_cad_kernel import registry

SRC = Path(mechfaber_cad_kernel.__file__).parent


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    """No adapter chosen, installed or loaded."""
    monkeypatch.setattr(registry, "_selected", None)
    monkeypatch.setattr(registry, "_loaded", None)
    monkeypatch.setattr(registry, "_installed", dict)
    monkeypatch.delenv(registry.ENV, raising=False)
    monkeypatch.delitem(sys.modules, "mechfaber_cad_kernel._native", raising=False)


def adapter(monkeypatch, name, version=mechfaber_cad_kernel.INTERFACE_VERSION):
    module = ModuleType(name)
    module.INTERFACE_VERSION = version
    monkeypatch.setitem(sys.modules, name, module)
    return module


def install(monkeypatch, **adapters):
    monkeypatch.setattr(registry, "_installed", lambda: dict(adapters))


def test_the_package_holds_nothing_compiled():
    assert not [p.name for p in SRC.rglob("*") if p.suffix in (".pyd", ".so", ".dll", ".dylib")]


def test_the_only_adapter_installed_is_used(monkeypatch):
    one = adapter(monkeypatch, "fake_one")
    install(monkeypatch, one="fake_one")
    assert registry.default_id() == "one"
    assert importlib.import_module("mechfaber_cad_kernel._native") is one


def test_none_installed_says_so():
    with pytest.raises(ImportError, match="no CAD kernel adapter is installed"):
        registry.module()


def test_several_installed_need_a_choice(monkeypatch):
    two = adapter(monkeypatch, "fake_two")
    install(monkeypatch, one="fake_one", two="fake_two")
    with pytest.raises(ImportError, match="several CAD kernel adapters"):
        registry.module()
    monkeypatch.setenv(registry.ENV, "two")
    assert registry.module() is two


def test_a_kernel_with_no_adapter_is_refused_and_not_kept(monkeypatch):
    one = adapter(monkeypatch, "fake_one")
    install(monkeypatch, one="fake_one")
    with pytest.raises(ImportError, match="no adapter for the kernel 'other'"):
        registry.select("other")
    assert registry.module() is one


def test_a_process_keeps_its_kernel(monkeypatch):
    one = adapter(monkeypatch, "fake_one")
    install(monkeypatch, one="fake_one", two="fake_two")
    assert registry.select("one") is one
    assert registry.select("one") is one
    with pytest.raises(RuntimeError, match="needs a new process"):
        registry.select("two")


def test_an_adapter_for_another_interface_is_refused(monkeypatch):
    adapter(monkeypatch, "fake_old", version="1.0")
    install(monkeypatch, old="fake_old")
    with pytest.raises(ImportError, match="built for version 1.0"):
        registry.module()
