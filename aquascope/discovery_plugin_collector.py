
import logging
from importlib.metadata import entry_points

from aquascope.collectors.base import BaseCollector

# Create a logger to report problems during plugin discovery.
logger = logging.getLogger(__name__)


def discover_collectors():
    """Discover and validate external collector plugins."""

    # Store successfully discovered and validated plugins.
    discovered = {}

    # Search for installed plugins in the specified entry-point group.
    for ep in entry_points(group="aquascope.collectors"):
        try:
            # Load the plugin provider.
            provider = ep.load()

            # Verify that the provider is a dictionary.
            if not isinstance(provider, dict):
                raise TypeError("Plugin provider must be a dictionary")

            # Retrieve the collector class and its metadata.
            collector = provider["collector"]
            metadata = provider["metadata"]

            # Verify that the collector is a class.
            if not isinstance(collector, type):
                raise TypeError("Collector must be a class")

            # Verify that the collector inherits from BaseCollector.
            if not issubclass(collector, BaseCollector):
                raise TypeError(
                    "Collector must inherit from BaseCollector"
                )

            # Verify that metadata is a dictionary.
            if not isinstance(metadata, dict):
                raise TypeError("Plugin metadata must be a dictionary")

            # Register the plugin only after all checks have passed.
            discovered[ep.name] = {
                "collector": collector,
                "metadata": metadata,
            }

        except Exception:
            # Log the error and continue discovering other plugins.
            logger.warning(
                "Skipping broken plugin %r",
                ep.name,
                exc_info=True,
            )

    # Return only successfully validated plugins.
    return discovered
