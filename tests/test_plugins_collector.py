"""Unit tests for external collector discovery in AquaScope.

Entry points are mocked so tests require no installed external plugins or network.
These tests cover discovery and basic provider validation, not registry integration.
"""

import logging
from unittest.mock import MagicMock

import pytest

from aquascope import discovery_plugin_collector as plugins
from aquascope.collectors.base import BaseCollector


# A minimal valid collector: BaseCollector requires these two methods.
class FakeCollector(BaseCollector):
    def fetch_raw(self, **kwargs):
        return []

    def normalise(self, raw):
        return []


class AnotherFakeCollector(BaseCollector):
    def fetch_raw(self, **kwargs):
        return []

    def normalise(self, raw):
        return []


class TestPluginDiscovery:
    """Verify that discovery returns valid plugins and skips broken ones."""

    @staticmethod
    def make_entry_point(name, provider=None, error=None):
        """Create a fake entry point with a controlled load() result."""
        ep = MagicMock()
        ep.name = name
        if error is not None:
            # Make load() raise the supplied exception instead of returning data.
            ep.load.side_effect = error
        else:
            ep.load.return_value = provider
        return ep

    @staticmethod
    def mock_entry_points(monkeypatch, entries):
        """Replace installed entry-point discovery with a fixed test list."""
        def fake_entry_points(*, group):
            # Discovery must look in AquaScope's dedicated plugin group.
            assert group == "aquascope.collectors"
            return entries

        monkeypatch.setattr(plugins, "entry_points", fake_entry_points)

    def test_no_plugins(self, monkeypatch):
        """No installed plugins should produce an empty dictionary."""
        self.mock_entry_points(monkeypatch, [])
        assert plugins.discover_collectors() == {}

    def test_discovers_one_valid_plugin(self, monkeypatch):
        """A valid plugin should expose its collector class and metadata."""
        metadata = {
            "key": "cote_d_ivoire_water",
            "label": "Côte d'Ivoire Water",
            "region": "Côte d'Ivoire",
            "description": "Hydrological observations from Côte d'Ivoire",
        }
        ep = self.make_entry_point(
            "cote_d_ivoire_water",
            {"collector": FakeCollector, "metadata": metadata},
        )
        self.mock_entry_points(monkeypatch, [ep])

        result = plugins.discover_collectors()

        assert set(result) == {"cote_d_ivoire_water"}
        assert result["cote_d_ivoire_water"]["collector"] is FakeCollector
        assert result["cote_d_ivoire_water"]["metadata"] is metadata
        ep.load.assert_called_once_with()

    def test_discovers_multiple_valid_plugins(self, monkeypatch):
        """All valid entry points should be returned."""
        cote_metadata = {"key": "cote_d_ivoire_water", "label": "Côte d'Ivoire Water"}
        brazil_metadata = {"key": "brazil_water", "label": "Brazil Water"}
        cote_ep = self.make_entry_point(
            "cote_d_ivoire_water",
            {"collector": FakeCollector, "metadata": cote_metadata},
        )
        brazil_ep = self.make_entry_point(
            "brazil_water",
            {"collector": AnotherFakeCollector, "metadata": brazil_metadata},
        )
        self.mock_entry_points(monkeypatch, [cote_ep, brazil_ep])

        result = plugins.discover_collectors()

        assert set(result) == {"cote_d_ivoire_water", "brazil_water"}
        assert result["cote_d_ivoire_water"]["collector"] is FakeCollector
        assert result["brazil_water"]["collector"] is AnotherFakeCollector
        cote_ep.load.assert_called_once_with()
        brazil_ep.load.assert_called_once_with()

    def test_skips_plugin_when_loading_raises(self, monkeypatch, caplog):
        """A failed import should be logged and ignored."""
        broken_ep = self.make_entry_point(
            "broken_water", error=ImportError("Missing plugin dependency")
        )
        self.mock_entry_points(monkeypatch, [broken_ep])

        with caplog.at_level(logging.WARNING, logger=plugins.__name__):
            result = plugins.discover_collectors()

        assert result == {}
        assert "Skipping broken plugin 'broken_water'" in caplog.text
        broken_ep.load.assert_called_once_with()

    @pytest.mark.parametrize("missing_field", ["collector", "metadata"])
    def test_skips_plugin_missing_required_field(
        self, monkeypatch, caplog, missing_field
    ):
        """Missing required provider fields should cause rejection."""
        provider = {
            "collector": FakeCollector,
            "metadata": {"key": "incomplete_water"},
        }
        del provider[missing_field]
        ep = self.make_entry_point("incomplete_water", provider)
        self.mock_entry_points(monkeypatch, [ep])

        with caplog.at_level(logging.WARNING, logger=plugins.__name__):
            result = plugins.discover_collectors()

        assert result == {}
        assert "Skipping broken plugin 'incomplete_water'" in caplog.text

    def test_broken_plugin_does_not_block_other_plugins(
        self, monkeypatch, caplog
    ):
        """Discovery should continue after encountering a broken plugin."""
        first_ep = self.make_entry_point(
            "first_water",
            {"collector": FakeCollector, "metadata": {"key": "first_water"}},
        )
        broken_ep = self.make_entry_point(
            "broken_water", error=RuntimeError("Plugin initialization failed")
        )
        second_ep = self.make_entry_point(
            "second_water",
            {"collector": AnotherFakeCollector, "metadata": {"key": "second_water"}},
        )
        self.mock_entry_points(monkeypatch, [first_ep, broken_ep, second_ep])

        with caplog.at_level(logging.WARNING, logger=plugins.__name__):
            result = plugins.discover_collectors()

        assert set(result) == {"first_water", "second_water"}
        assert result["first_water"]["collector"] is FakeCollector
        assert result["second_water"]["collector"] is AnotherFakeCollector
        assert "Skipping broken plugin 'broken_water'" in caplog.text
        first_ep.load.assert_called_once_with()
        broken_ep.load.assert_called_once_with()
        second_ep.load.assert_called_once_with()

    @pytest.mark.parametrize(
        "invalid_collector",
        ["not_a_class", 42, object(), dict],
        ids=["string", "integer", "instance", "unrelated_class"],
    )
    def test_rejects_invalid_collector(self, monkeypatch, caplog, invalid_collector):
        """Collectors must be classes derived from BaseCollector."""
        ep = self.make_entry_point(
            "invalid_collector",
            {"collector": invalid_collector, "metadata": {"key": "invalid_collector"}},
        )
        self.mock_entry_points(monkeypatch, [ep])

        with caplog.at_level(logging.WARNING, logger=plugins.__name__):
            result = plugins.discover_collectors()

        assert result == {}
        assert "Skipping broken plugin 'invalid_collector'" in caplog.text

    @pytest.mark.parametrize("provider", [None, "not_a_dictionary", []])
    def test_rejects_invalid_provider(self, monkeypatch, caplog, provider):
        """A plugin provider must be a dictionary."""
        ep = self.make_entry_point("invalid_provider", provider)
        self.mock_entry_points(monkeypatch, [ep])

        with caplog.at_level(logging.WARNING, logger=plugins.__name__):
            result = plugins.discover_collectors()

        assert result == {}
        assert "Skipping broken plugin 'invalid_provider'" in caplog.text

    @pytest.mark.parametrize("metadata", [None, "not_a_dictionary", []])
    def test_rejects_invalid_metadata(self, monkeypatch, caplog, metadata):
        """Plugin metadata must be a dictionary."""
        ep = self.make_entry_point(
            "invalid_metadata", {"collector": FakeCollector, "metadata": metadata}
        )
        self.mock_entry_points(monkeypatch, [ep])

        with caplog.at_level(logging.WARNING, logger=plugins.__name__):
            result = plugins.discover_collectors()

        assert result == {}
        assert "Skipping broken plugin 'invalid_metadata'" in caplog.text
