# tests/test_registry_core_install.py
"""Every registered source must build with only the core dependencies (#886).

CI installs ``.[dev,all]``, and one of the extras pulls in urllib3, so an
undeclared import can pass CI and still crash on ``pip install aquascope``.
This test blocks the usual suspect in a fresh interpreter so the in-process
fixtures in test_registry.py cannot mask it.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap


def test_every_source_builds_without_urllib3():
    code = textwrap.dedent(
        """
        import sys

        # A None entry makes `import urllib3` raise ImportError.
        sys.modules["urllib3"] = None

        from aquascope.registry import build_collector, source_keys

        failures = []
        for key in source_keys():
            try:
                build_collector(key)
            except Exception as exc:
                failures.append(f"{key}: {type(exc).__name__}: {exc}")

        if failures:
            print("\\n".join(failures), file=sys.stderr)
            sys.exit(1)
        """
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, f"sources failed to build without urllib3:\n{result.stderr}"
