# Example collector plugin: SMHI (Sweden)

A complete AquaScope collector published as its own pip package. Installing it adds
a source called `smhi_example` to AquaScope, with no change to AquaScope's code.
It reads daily discharge from the open data API of the Swedish Meteorological and
Hydrological Institute (SMHI, CC BY 4.0) and needs no API key.

Copy this folder to start your own plugin; the guide
[Publishing a collector plugin](../../docs/guides/publishing_a_plugin.md) explains each part.

```
plugin-template/
├── pyproject.toml                 # package name + the "aquascope.collectors" entry point
└── aquascope_smhi_example/
    ├── __init__.py                # PLUGIN = {"collector": ..., "metadata": {...}}
    └── collector.py               # SMHIDischargeCollector(BaseCollector)
```

## Try it

From the root of an AquaScope checkout, with AquaScope installed:

```bash
pip install -e examples/plugin-template
aquascope list-sources          # smhi_example is now in the list
python -c "from aquascope.registry import build_collector; print(build_collector('smhi_example').collect()[-1])"
```

`collect()` returns the last 365 days at Abisko (station 2357) by default. Pass
`station_id=` for another station (`build_collector('smhi_example').stations()` lists them)
and `last_days=None` for the whole history.

To remove it: `pip uninstall aquascope-smhi-example`.
