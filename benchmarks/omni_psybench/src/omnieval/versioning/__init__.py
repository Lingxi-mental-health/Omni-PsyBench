"""Public evaluation version resolution, independent of providers and clients."""

from .catalog import catalog, resolve_release, select_release

__all__ = ["catalog", "resolve_release", "select_release"]
