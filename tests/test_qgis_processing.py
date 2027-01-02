"""Tests for QGIS Processing algorithm registration with mocked QGIS modules."""

import importlib
import sys
import types

import pytest


class _Parameter:
    Integer = 0
    Double = 1

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.name = args[0] if args else kwargs.get("name")


class _Algorithm:
    def __init__(self):
        self.parameters = []

    def addParameter(self, parameter):  # noqa: N802
        self.parameters.append(parameter)
        return True


class _Provider:
    def __init__(self):
        self.algorithms = []

    def addAlgorithm(self, algorithm):  # noqa: N802
        self.algorithms.append(algorithm)
        return True


class _Registry:
    def __init__(self):
        self.providers = []

    def addProvider(self, provider):  # noqa: N802
        self.providers.append(provider)
        return True

    def removeProvider(self, provider):  # noqa: N802
        self.providers = [item for item in self.providers if item is not provider]


def _install_qgis_modules(monkeypatch):
    qgis = types.ModuleType("qgis")
    core = types.ModuleType("qgis.core")
    pyqt = types.ModuleType("qgis.PyQt")
    qtcore = types.ModuleType("qgis.PyQt.QtCore")
    widgets = types.ModuleType("qgis.PyQt.QtWidgets")

    class QVariant:
        String = 10
        Int = 2
        Double = 6
        Bool = 1

    class QgsWkbTypes:
        NoGeometry = 100

    class QgsFeatureSink:
        FastInsert = 2

    registry = _Registry()

    class QgsApplication:
        @staticmethod
        def processingRegistry():  # noqa: N802
            return registry

    class QgsFields:
        def __init__(self):
            self._fields = []

        def append(self, field):
            self._fields.append(field)

        def count(self):
            return len(self._fields)

        def at(self, index):
            name = self._fields[index][0]
            return type("F", (), {"name": lambda self, value=name: value})()

    qtcore.QVariant = QVariant
    qtcore.Qt = type("Qt", (), {"RightDockWidgetArea": 1})
    core.QgsFeature = type(
        "QgsFeature",
        (),
        {
            "__init__": lambda self, fields=None: None,
            "setAttributes": lambda self, values: None,
        },
    )
    core.QgsFeatureSink = QgsFeatureSink
    core.QgsField = lambda name, type_: (name, type_)
    core.QgsFields = QgsFields
    core.QgsProcessingAlgorithm = _Algorithm
    core.QgsProcessingException = type("QgsProcessingException", (Exception,), {})
    core.QgsProcessingParameterEnum = _Parameter
    core.QgsProcessingParameterFeatureSink = _Parameter
    core.QgsProcessingParameterFile = _Parameter
    core.QgsProcessingParameterFileDestination = _Parameter
    core.QgsProcessingParameterNumber = _Parameter
    core.QgsProcessingParameterString = _Parameter
    core.QgsProcessingProvider = _Provider
    core.QgsWkbTypes = QgsWkbTypes
    core.QgsApplication = QgsApplication
    core.Qgis = type("Qgis", (), {"Info": 0, "Warning": 1})
    core.QgsCategorizedSymbolRenderer = type("QgsCategorizedSymbolRenderer", (), {})
    core.QgsCoordinateTransform = type("QgsCoordinateTransform", (), {})
    core.QgsFeatureRequest = type("QgsFeatureRequest", (), {})
    core.QgsMarkerSymbol = type("QgsMarkerSymbol", (), {})
    core.QgsProject = type("QgsProject", (), {})
    core.QgsRendererCategory = type("QgsRendererCategory", (), {})
    core.QgsVectorLayer = type("QgsVectorLayer", (), {})

    for name in (
        "QCheckBox",
        "QDockWidget",
        "QLabel",
        "QLineEdit",
        "QListWidget",
        "QMessageBox",
        "QPushButton",
        "QTextBrowser",
        "QVBoxLayout",
        "QWidget",
    ):
        setattr(widgets, name, type(name, (), {"__init__": lambda self, *args, **kwargs: None}))

    qgis.core = core
    qgis.PyQt = pyqt
    pyqt.QtCore = qtcore
    pyqt.QtWidgets = widgets

    monkeypatch.setitem(sys.modules, "qgis", qgis)
    monkeypatch.setitem(sys.modules, "qgis.core", core)
    monkeypatch.setitem(sys.modules, "qgis.PyQt", pyqt)
    monkeypatch.setitem(sys.modules, "qgis.PyQt.QtCore", qtcore)
    monkeypatch.setitem(sys.modules, "qgis.PyQt.QtWidgets", widgets)
    return registry


def _reload_plugin_modules():
    for name in list(sys.modules):
        if name == "integrations.qgis.aquascope_gauges" or name.startswith("integrations.qgis.aquascope_gauges."):
            del sys.modules[name]
    return importlib.import_module("integrations.qgis.aquascope_gauges.processing")


@pytest.fixture
def processing_module(monkeypatch):
    _install_qgis_modules(monkeypatch)
    return _reload_plugin_modules()


def test_provider_registers_three_algorithms(processing_module):
    provider = processing_module.AquaScopeProvider()
    provider.loadAlgorithms()
    names = [algorithm.name() for algorithm in provider.algorithms]
    assert names == ["flood_frequency", "flow_duration", "trend_analysis"]
    assert provider.id() == "aquascope"
    assert provider.name() == "AquaScope"


def test_flood_algorithm_exposes_method_and_gauge_parameters(processing_module):
    algorithm = processing_module.FloodFrequencyAlgorithm()
    algorithm.initAlgorithm()
    names = [parameter.name for parameter in algorithm.parameters]
    assert "SOURCE" in names
    assert "STATION_ID" in names
    assert "METHOD" in names
    assert "RETURN_PERIODS" in names
    assert "OUTPUT" in names


def test_flow_duration_algorithm_exposes_percentiles(processing_module):
    algorithm = processing_module.FlowDurationAlgorithm()
    algorithm.initAlgorithm()
    names = [parameter.name for parameter in algorithm.parameters]
    assert "PERCENTILES" in names
    assert algorithm.displayName() == "Flow duration analysis"


def test_trend_algorithm_exposes_alpha(processing_module):
    algorithm = processing_module.TrendAnalysisAlgorithm()
    algorithm.initAlgorithm()
    names = [parameter.name for parameter in algorithm.parameters]
    assert "ALPHA" in names
    assert algorithm.name() == "trend_analysis"


def test_plugin_registers_provider_when_analysis_is_available(monkeypatch):
    registry = _install_qgis_modules(monkeypatch)
    _reload_plugin_modules()
    plugin_module = importlib.import_module("integrations.qgis.aquascope_gauges.plugin")

    class Iface:
        def messageBar(self):  # noqa: N802
            return self

        def pushMessage(self, *args, **kwargs):  # noqa: N802
            raise AssertionError("analysis should be available")

    plugin = plugin_module.AquaScopePlugin(Iface())
    plugin._setup_processing()
    assert plugin.provider is not None
    assert registry.providers == [plugin.provider]
    plugin._unload_processing()
    assert plugin.provider is None
    assert registry.providers == []


def test_plugin_skips_provider_when_analysis_is_unavailable(monkeypatch):
    _install_qgis_modules(monkeypatch)
    _reload_plugin_modules()
    plugin_module = importlib.import_module("integrations.qgis.aquascope_gauges.plugin")
    analysis = importlib.import_module("integrations.qgis.aquascope_gauges.analysis")
    monkeypatch.setattr(analysis, "analysis_available", lambda: False)

    messages = []

    class Bar:
        def pushMessage(self, title, message, **kwargs):  # noqa: N802
            messages.append(message)

    class Iface:
        def messageBar(self):  # noqa: N802
            return Bar()

    plugin = plugin_module.AquaScopePlugin(Iface())
    plugin._setup_processing()
    assert plugin.provider is None
    assert messages
    assert "Explorer" in messages[0]
