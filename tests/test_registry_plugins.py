"""Plugin sources in the registry and the factory (#55).

``register_plugin_sources()`` reads ``registry.discover_collectors()``; every
test replaces that function with a fake, so no real package is installed.
The ``clean_registry`` fixture puts ``SOURCES`` and ``_PLUGIN_COLLECTORS``
back as they were, so a fake plugin never leaks into the other test files.
"""

from __future__ import annotations

import logging

import pytest

from aquascope import registry
from aquascope.collectors.base import BaseCollector
from aquascope.registry import (
    BUILTIN_SOURCE_KEYS,
    SOURCES,
    SourceMeta,
    build_collector,
    redistributable_sources,
    source_keys,
    station_sources,
)


class DummyCollector(BaseCollector):
    """Records the arguments it was built with; never touches the network."""

    name = "dummy"

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def fetch_raw(self, **kwargs):
        return []

    def normalise(self, raw):
        return []


def _metadata(**overrides) -> dict:
    meta = {
        "label": "Dummy gauges",
        "region": "Testland",
        "description": "A fake source for the tests",
        "variables": ("discharge",),
        "supports_station_lookup": True,
    }
    meta.update(overrides)
    return meta


def _plugin(collector=DummyCollector, **meta_overrides) -> dict:
    return {"collector": collector, "metadata": _metadata(**meta_overrides)}


@pytest.fixture
def clean_registry():
    sources_before = dict(SOURCES)
    plugins_before = dict(registry._PLUGIN_COLLECTORS)
    yield
    SOURCES.clear()
    SOURCES.update(sources_before)
    registry._PLUGIN_COLLECTORS.clear()
    registry._PLUGIN_COLLECTORS.update(plugins_before)


@pytest.fixture
def install(monkeypatch, clean_registry):
    """``install({"name": plugin, ...})`` fakes the discovered plugins and registers them."""

    def _install(discovered: dict) -> None:
        monkeypatch.setattr(registry, "discover_collectors", lambda: discovered)
        registry.register_plugin_sources()

    return _install


# ── SourceMeta lookup ───────────────────────────────────────────────────


def test_valid_plugin_is_a_source(install):
    install({"dummy": _plugin()})
    meta = SOURCES["dummy"]
    assert isinstance(meta, SourceMeta)
    assert meta.key == "dummy"
    assert meta.label == "Dummy gauges"
    assert meta.variables == ("discharge",)
    assert registry._PLUGIN_COLLECTORS["dummy"] is DummyCollector


def test_plugin_shows_up_in_helper_lists(install):
    install({"dummy": _plugin(redistributable=True, license="CC-BY-4.0")})
    assert "dummy" in source_keys()
    assert "dummy" in station_sources()
    assert "dummy" in station_sources("discharge")
    assert "dummy" not in station_sources("water_quality")
    assert "dummy" in redistributable_sources()


def test_optional_fields_take_their_defaults(install):
    install({"dummy": _plugin()})
    meta = SOURCES["dummy"]
    assert meta.redistributable is False
    assert meta.license == "unknown"
    assert meta.requires_api_key is False
    assert meta.browser_reachable is True


def test_metadata_key_is_forced_to_the_entry_point_name(install):
    install({"dummy": _plugin(key="something_else")})
    assert SOURCES["dummy"].key == "dummy"
    assert "something_else" not in SOURCES


def test_plugin_metadata_dict_is_not_mutated(install):
    plugin = _plugin(key="something_else")
    install({"dummy": plugin})
    assert plugin["metadata"]["key"] == "something_else"


# ── Rejected plugins ────────────────────────────────────────────────────


def test_builtin_wins_on_key_collision(install, caplog):
    usgs_before = SOURCES["usgs"]
    with caplog.at_level(logging.WARNING, logger="aquascope.registry"):
        install({"usgs": _plugin(label="Fake USGS")})
    assert SOURCES["usgs"] is usgs_before
    assert "usgs" not in registry._PLUGIN_COLLECTORS
    assert type(build_collector("usgs")).__name__ == "USGSCollector"
    assert "usgs" in caplog.text


@pytest.mark.parametrize(
    "plugin",
    [
        {"collector": DummyCollector},  # no metadata
        {"collector": DummyCollector, "metadata": None},
        {"collector": DummyCollector, "metadata": "not a dict"},
        {"collector": DummyCollector, "metadata": ["label", "region"]},
    ],
    ids=["missing", "none", "string", "list"],
)
def test_metadata_that_is_not_a_dict_is_rejected(install, caplog, plugin):
    with caplog.at_level(logging.WARNING, logger="aquascope.registry"):
        install({"broken": plugin})
    assert "broken" not in SOURCES
    assert "broken" not in registry._PLUGIN_COLLECTORS
    assert "broken" in caplog.text


@pytest.mark.parametrize("missing", ["label", "region", "description"])
def test_missing_required_field_is_rejected(install, caplog, missing):
    plugin = _plugin()
    del plugin["metadata"][missing]
    with caplog.at_level(logging.WARNING, logger="aquascope.registry"):
        install({"broken": plugin})
    assert "broken" not in SOURCES
    assert "broken" in caplog.text


def test_unknown_field_is_rejected(install, caplog):
    with caplog.at_level(logging.WARNING, logger="aquascope.registry"):
        install({"broken": _plugin(not_a_field=1)})
    assert "broken" not in SOURCES
    assert "broken" in caplog.text


def test_unknown_variable_is_rejected(install, caplog):
    with caplog.at_level(logging.WARNING, logger="aquascope.registry"):
        install({"broken": _plugin(variables=("unicorn_density",))})
    assert "broken" not in SOURCES
    assert "broken" in caplog.text


def test_one_bad_plugin_does_not_stop_the_others(install):
    install(
        {
            "first_ok": _plugin(),
            "usgs": _plugin(),
            "no_meta": {"collector": DummyCollector},
            "bad_variable": _plugin(variables=("unicorn_density",)),
            "second_ok": _plugin(),
        }
    )
    assert {"first_ok", "second_ok"} <= set(SOURCES)
    assert not {"no_meta", "bad_variable"} & set(SOURCES)
    assert set(registry._PLUGIN_COLLECTORS) >= {"first_ok", "second_ok"}


# ── build_collector ─────────────────────────────────────────────────────


def test_build_plugin_without_arguments(install):
    install({"dummy": _plugin()})
    collector = build_collector("dummy")
    assert isinstance(collector, DummyCollector)
    assert collector.kwargs == {}


def test_build_plugin_passes_api_key(install):
    install({"dummy": _plugin()})
    assert build_collector("dummy", api_key="K").kwargs == {"api_key": "K"}


def test_build_plugin_drops_api_key_none(install):
    install({"dummy": _plugin()})
    assert "api_key" not in build_collector("dummy", api_key=None).kwargs


def test_build_plugin_passes_other_kwargs(install):
    install({"dummy": _plugin()})
    collector = build_collector("dummy", api_key="K", zone="nord")
    assert collector.kwargs == {"api_key": "K", "zone": "nord"}


def test_build_unknown_source_still_raises(install):
    install({"dummy": _plugin()})
    with pytest.raises(ValueError, match="Unknown source"):
        build_collector("does_not_exist")


# ── No plugin installed ─────────────────────────────────────────────────


def test_no_plugin_installed_changes_nothing(install):
    before = dict(SOURCES)
    install({})
    assert dict(SOURCES) == before
    assert set(BUILTIN_SOURCE_KEYS) <= set(SOURCES)


def test_builtin_keys_are_the_shipped_sources():
    assert "usgs" in BUILTIN_SOURCE_KEYS
    assert BUILTIN_SOURCE_KEYS <= set(SOURCES)


@pytest.mark.parametrize("key", sorted(BUILTIN_SOURCE_KEYS))
def test_builtin_collectors_still_build(key):
    assert isinstance(build_collector(key), BaseCollector)
