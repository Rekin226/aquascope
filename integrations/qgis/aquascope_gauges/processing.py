"""QGIS Processing algorithms for optional AquaScope hydrological analysis."""

from qgis.core import (
    QgsFeature,
    QgsFeatureSink,
    QgsField,
    QgsFields,
    QgsProcessingAlgorithm,
    QgsProcessingException,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFile,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterNumber,
    QgsProcessingParameterString,
    QgsProcessingProvider,
    QgsWkbTypes,
)
from qgis.PyQt.QtCore import QVariant

from .analysis import (
    DEFAULT_PERCENTILES,
    DEFAULT_RETURN_PERIODS,
    DISCHARGE_VARIABLE,
    FLOOD_METHODS,
    TREND_METHODS,
    AnalysisError,
    load_analysis_series,
    run_flood_frequency,
    run_flow_duration,
    run_trend_analysis,
    write_svg_plot,
)

PROVIDER_ID = "aquascope"


def _fields(pairs):
    fields = QgsFields()
    type_map = {
        "str": QVariant.String,
        "int": QVariant.Int,
        "float": QVariant.Double,
        "bool": QVariant.Bool,
    }
    for name, kind in pairs:
        fields.append(QgsField(name, type_map[kind]))
    return fields


def _add_rows(sink, fields, rows):
    names = [fields.at(index).name() for index in range(fields.count())]
    for row in rows:
        feature = QgsFeature(fields)
        feature.setAttributes([row.get(name) for name in names])
        sink.addFeature(feature, getattr(QgsFeatureSink, "FastInsert", 0))


class _GaugeAlgorithm(QgsProcessingAlgorithm):
    """Shared station, file and output parameters."""

    SOURCE = "SOURCE"
    STATION_ID = "STATION_ID"
    VARIABLE = "VARIABLE"
    INPUT_FILE = "INPUT_FILE"
    OUTPUT = "OUTPUT"
    PLOT = "PLOT"

    def group(self):
        return "Hydrological analysis"

    def groupId(self):  # noqa: N802
        return "hydrology"

    def createInstance(self):  # noqa: N802
        return self.__class__()

    def _add_gauge_parameters(self):
        self.addParameter(QgsProcessingParameterString(self.SOURCE, "Source", optional=True))
        self.addParameter(QgsProcessingParameterString(self.STATION_ID, "Station ID", optional=True))
        self.addParameter(
            QgsProcessingParameterString(
                self.VARIABLE,
                "Variable",
                defaultValue=DISCHARGE_VARIABLE,
            )
        )
        self.addParameter(
            QgsProcessingParameterFile(
                self.INPUT_FILE,
                "Local observation CSV (optional)",
                optional=True,
                extension="csv",
            )
        )
        self.addParameter(
            QgsProcessingParameterFileDestination(
                self.PLOT,
                "Plot SVG (optional)",
                optional=True,
                fileFilter="SVG files (*.svg)",
            )
        )

    def _series_from_parameters(self, parameters, context):
        source = self.parameterAsString(parameters, self.SOURCE, context).strip()
        station_id = self.parameterAsString(parameters, self.STATION_ID, context).strip()
        variable = self.parameterAsString(parameters, self.VARIABLE, context).strip() or DISCHARGE_VARIABLE
        input_file = self.parameterAsFile(parameters, self.INPUT_FILE, context).strip()
        if not input_file and (not source or not station_id):
            raise QgsProcessingException("Provide a source and station ID, or a local observation CSV.")
        try:
            series = load_analysis_series(
                source=source,
                station_id=station_id,
                variable=variable,
                input_file=input_file,
            )
        except AnalysisError as exc:
            raise QgsProcessingException(str(exc)) from exc
        return series, source, station_id, variable

    def _write_outputs(self, parameters, context, result, fields):
        (sink, dest_id) = self.parameterAsSink(
            parameters,
            self.OUTPUT,
            context,
            fields,
            QgsWkbTypes.NoGeometry,
        )
        if sink is None:
            raise QgsProcessingException("Could not create the result table.")
        _add_rows(sink, fields, result["rows"])

        plot_path = self.parameterAsFileOutput(parameters, self.PLOT, context)
        if plot_path:
            write_svg_plot(
                plot_path,
                result["plot_title"],
                result["plot_points"],
                x_label=result["x_label"],
                y_label=result["y_label"],
            )
        return dest_id, plot_path


class FloodFrequencyAlgorithm(_GaugeAlgorithm):
    METHOD = "METHOD"
    RETURN_PERIODS = "RETURN_PERIODS"
    YEAR_START_MONTH = "YEAR_START_MONTH"

    def name(self):
        return "flood_frequency"

    def displayName(self):  # noqa: N802
        return "Flood frequency analysis"

    def shortHelpString(self):  # noqa: N802
        return (
            "Fit a flood-frequency distribution to a gauge discharge series "
            "using aquascope.api.flood_analysis. Provide a source and station "
            "ID, or a local CSV with date and value columns."
        )

    def initAlgorithm(self, config=None):  # noqa: N802
        self._add_gauge_parameters()
        self.addParameter(
            QgsProcessingParameterEnum(
                self.METHOD,
                "Method",
                options=list(FLOOD_METHODS),
                defaultValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.RETURN_PERIODS,
                "Return periods (years)",
                defaultValue=",".join(str(period) for period in DEFAULT_RETURN_PERIODS),
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.YEAR_START_MONTH,
                "Year start month",
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=10,
                minValue=1,
                maxValue=12,
            )
        )
        self.addParameter(QgsProcessingParameterFeatureSink(self.OUTPUT, "Flood frequency table"))

    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        series, source, station_id, variable = self._series_from_parameters(parameters, context)
        method_index = self.parameterAsEnum(parameters, self.METHOD, context)
        method = FLOOD_METHODS[method_index]
        return_periods = self.parameterAsString(parameters, self.RETURN_PERIODS, context)
        year_start_month = self.parameterAsInt(parameters, self.YEAR_START_MONTH, context)
        try:
            result = run_flood_frequency(
                series,
                method=method,
                return_periods=return_periods,
                year_start_month=year_start_month,
                source=source,
                station_id=station_id,
                variable=variable,
            )
        except AnalysisError as exc:
            raise QgsProcessingException(str(exc)) from exc

        fields = _fields(
            [
                ("source", "str"),
                ("station_id", "str"),
                ("variable", "str"),
                ("method", "str"),
                ("distribution", "str"),
                ("n_years", "int"),
                ("return_period", "int"),
                ("discharge", "float"),
                ("ci_low", "float"),
                ("ci_high", "float"),
            ]
        )
        dest_id, plot_path = self._write_outputs(parameters, context, result, fields)
        feedback.pushInfo(result["summary"])
        outputs = {self.OUTPUT: dest_id}
        if plot_path:
            outputs[self.PLOT] = plot_path
        return outputs


class FlowDurationAlgorithm(_GaugeAlgorithm):
    PERCENTILES = "PERCENTILES"

    def name(self):
        return "flow_duration"

    def displayName(self):  # noqa: N802
        return "Flow duration analysis"

    def shortHelpString(self):  # noqa: N802
        return "Compute a flow-duration curve for a gauge discharge series using aquascope.api.flow_duration."

    def initAlgorithm(self, config=None):  # noqa: N802
        self._add_gauge_parameters()
        self.addParameter(
            QgsProcessingParameterString(
                self.PERCENTILES,
                "Exceedance percentiles",
                defaultValue=",".join(str(value) for value in DEFAULT_PERCENTILES),
                optional=True,
            )
        )
        self.addParameter(QgsProcessingParameterFeatureSink(self.OUTPUT, "Flow duration table"))

    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        series, source, station_id, variable = self._series_from_parameters(parameters, context)
        percentiles = self.parameterAsString(parameters, self.PERCENTILES, context)
        try:
            result = run_flow_duration(
                series,
                percentiles=percentiles,
                source=source,
                station_id=station_id,
                variable=variable,
            )
        except AnalysisError as exc:
            raise QgsProcessingException(str(exc)) from exc

        fields = _fields(
            [
                ("source", "str"),
                ("station_id", "str"),
                ("variable", "str"),
                ("exceedance", "float"),
                ("discharge", "float"),
            ]
        )
        dest_id, plot_path = self._write_outputs(parameters, context, result, fields)
        feedback.pushInfo(result["summary"])
        outputs = {self.OUTPUT: dest_id}
        if plot_path:
            outputs[self.PLOT] = plot_path
        return outputs


class TrendAnalysisAlgorithm(_GaugeAlgorithm):
    METHOD = "METHOD"
    ALPHA = "ALPHA"

    def name(self):
        return "trend_analysis"

    def displayName(self):  # noqa: N802
        return "Trend analysis"

    def shortHelpString(self):  # noqa: N802
        return (
            "Run a Mann-Kendall trend test with Sen's slope on a gauge "
            "observation series using aquascope.api.trend_analysis."
        )

    def initAlgorithm(self, config=None):  # noqa: N802
        self._add_gauge_parameters()
        self.addParameter(
            QgsProcessingParameterEnum(
                self.METHOD,
                "Method",
                options=list(TREND_METHODS),
                defaultValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.ALPHA,
                "Significance level",
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.05,
                minValue=0.001,
                maxValue=0.5,
            )
        )
        self.addParameter(QgsProcessingParameterFeatureSink(self.OUTPUT, "Trend table"))

    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        series, source, station_id, variable = self._series_from_parameters(parameters, context)
        method_index = self.parameterAsEnum(parameters, self.METHOD, context)
        method = TREND_METHODS[method_index]
        alpha = self.parameterAsDouble(parameters, self.ALPHA, context)
        try:
            result = run_trend_analysis(
                series,
                method=method,
                alpha=alpha,
                source=source,
                station_id=station_id,
                variable=variable,
            )
        except AnalysisError as exc:
            raise QgsProcessingException(str(exc)) from exc

        fields = _fields(
            [
                ("source", "str"),
                ("station_id", "str"),
                ("variable", "str"),
                ("method", "str"),
                ("trend", "str"),
                ("significant", "bool"),
                ("p_value", "float"),
                ("slope", "float"),
                ("tau", "float"),
                ("z_stat", "float"),
                ("alpha", "float"),
                ("n_samples", "int"),
                ("start", "str"),
                ("end", "str"),
            ]
        )
        dest_id, plot_path = self._write_outputs(parameters, context, result, fields)
        feedback.pushInfo(result["summary"])
        outputs = {self.OUTPUT: dest_id}
        if plot_path:
            outputs[self.PLOT] = plot_path
        return outputs


class AquaScopeProvider(QgsProcessingProvider):
    """Processing provider registered when aquascope.api is importable."""

    def loadAlgorithms(self):  # noqa: N802
        self.addAlgorithm(FloodFrequencyAlgorithm())
        self.addAlgorithm(FlowDurationAlgorithm())
        self.addAlgorithm(TrendAnalysisAlgorithm())

    def id(self):  # noqa: A003
        return PROVIDER_ID

    def name(self):
        return "AquaScope"

    def longName(self):  # noqa: N802
        return "AquaScope hydrological analysis"
