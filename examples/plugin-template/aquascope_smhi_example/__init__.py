"""An example AquaScope collector plugin (SMHI, Sweden).

AquaScope loads ``PLUGIN`` through the ``aquascope.collectors`` entry point declared
in ``pyproject.toml``. It must be a dict with two keys:

- ``collector``: a class that inherits from ``aquascope.collectors.base.BaseCollector``;
- ``metadata``: the fields of ``aquascope.registry.SourceMeta``. ``label``, ``region``
  and ``description`` are required; ``key`` is not needed, because AquaScope always
  uses the entry-point name as the source key.
"""

from aquascope_smhi_example.collector import SMHIDischargeCollector, SMHIDischargeReading

PLUGIN = {
    "collector": SMHIDischargeCollector,
    "metadata": {
        "label": "SMHI Hydrological Observations (example plugin)",
        "region": "Sweden",
        "description": "Daily discharge at Swedish gauging stations, from the SMHI open data API",
        "agency": "Swedish Meteorological and Hydrological Institute (SMHI)",
        "country": "SWE",
        "homepage": "https://opendata.smhi.se/apidocs/hydroobs/",
        "variables": ("discharge",),
        "supports_station_lookup": True,
        "output_model": "SMHIDischargeReading",
        "license": "CC-BY-4.0",
        "redistributable": True,
        "attribution": "Source: SMHI, open data under CC BY 4.0.",
    },
}

__all__ = ["PLUGIN", "SMHIDischargeCollector", "SMHIDischargeReading"]
