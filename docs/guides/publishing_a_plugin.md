# Publishing a Collector Plugin

A collector does not have to live inside AquaScope. You can publish it in your own pip
package: once that package is installed, AquaScope finds the collector and treats it like
a built-in source. `build_collector()`, `aquascope list-sources` and the dashboard all
use it, and nothing in AquaScope's code changes.

Choose a plugin when the source is specific to your organisation or region, when you want
to release on your own schedule, or while a source waits for review. To add a source to
AquaScope itself, follow [Adding a data source](adding_data_source.md) instead.

A complete, working example lives in
[`examples/plugin-template/`](https://github.com/Rekin226/aquascope/tree/main/examples/plugin-template):
a plugin for the Swedish SMHI discharge API. Copy it and change the names.

## Step 0: Verify the source terms

The same rules apply as for a built-in source: read the publisher's terms first and record
the licence, the attribution and whether redistribution is allowed. See
[Step 0 of Adding a data source](adding_data_source.md#step-0-verify-the-source-terms).

## Step 1: Write the collector

Subclass `BaseCollector` and implement `fetch_raw()` and `normalise()`. Override
`stations()` if the source has a station catalog.

```python
from datetime import datetime

from pydantic import BaseModel

from aquascope.collectors.base import BaseCollector, CollectorError
from aquascope.utils.http_client import CachedHTTPClient


class MyReading(BaseModel):
    source: str = "my_source"
    station_id: str
    reading_datetime: datetime
    discharge_cms: float


class MyCollector(BaseCollector):
    name = "my_source"

    def __init__(self, client: CachedHTTPClient | None = None, **kwargs):
        super().__init__(client=client or CachedHTTPClient(base_url="https://api.example.org"))

    def fetch_raw(self, *, station_id: str | None = None, **kwargs):
        path = f"stations/{station_id or 'DEFAULT'}/data"
        try:
            return self.client.get_json(path)
        except Exception as exc:
            raise CollectorError(f"My source failed for {path}: {exc}", source=self.name, url=path, cause=exc) from exc

    def normalise(self, raw):
        return [MyReading(station_id=r["id"], reading_datetime=r["time"], discharge_cms=r["q"]) for r in raw]
```

Three points differ from a built-in collector:

- **Define your own record model.** AquaScope's models such as `StreamflowReading` take a
  `source` from the `DataSource` enum, which a plugin cannot extend.
- **Accept `**kwargs` in `__init__`.** `build_collector()` creates the collector with the
  options it was given, plus `api_key` when one is set.
- **Give `fetch_raw()` usable defaults.** The dashboard's collect page has no station field
  for plugin sources, so it calls `collect()` without arguments.

Two points are the same as for a built-in collector. Raise `CollectorError` from `fetch_raw()`
when the source fails, so callers can tell a failure from an empty result. And accept an
optional `client` in `__init__`, so tests can pass a stand-in client instead of reaching the
network (see `tests/test_example_plugin.py`).

## Step 2: Export the plugin

In your package's `__init__.py`, export a dict with the collector class and the source's
metadata:

```python
PLUGIN = {
    "collector": MyCollector,
    "metadata": {
        "label": "My Agency Water Data",
        "region": "My Country",
        "description": "Daily discharge at My Agency's gauges",
        "agency": "My Agency",
        "country": "XYZ",
        "variables": ("discharge",),
        "license": "CC-BY-4.0",
        "redistributable": True,
        "attribution": "Source: My Agency.",
    },
}
```

The metadata fields are those of `SourceMeta` in `aquascope/registry.py`. `label`, `region`
and `description` are required; the others have defaults. `variables` must use names from
`aquascope.schemas.station.VARIABLES`. Leave out `key`: the source key is always the
entry-point name.

## Step 3: Declare the entry point

In `pyproject.toml`, register the dict under the `aquascope.collectors` group:

```toml
[project]
name = "aquascope-my-source"
dependencies = ["aquascope"]

[project.entry-points."aquascope.collectors"]
my_source = "aquascope_my_source:PLUGIN"
```

The name on the left, `my_source`, becomes the source key.

## Step 4: Install and check

```bash
pip install -e .
aquascope list-sources        # my_source appears in the list
python -c "from aquascope.registry import build_collector; print(build_collector('my_source').collect()[:3])"
```

AquaScope reads the entry points when `aquascope.registry` is imported, so restart Python or
the dashboard after installing.

## What AquaScope checks

When it loads a plugin, AquaScope skips it with a warning in the log, and carries on with the
other sources, if:

- the entry point cannot be imported;
- it does not point to a dict with `collector` and `metadata` keys;
- `collector` is not a class that inherits from `BaseCollector`;
- the metadata does not build a valid `SourceMeta` (a missing required field, an unknown
  variable, an unknown field name).

A plugin can never replace a built-in source: if its key is already used, the built-in source
wins and the plugin is skipped with a warning. Pick a key that names your organisation or
region to avoid clashes.

## Publishing

Name the package `aquascope-<something>` so it is easy to find, state the data licence in its
README, and publish it to PyPI as any other package. Users then install it with
`pip install aquascope-<something>`.
