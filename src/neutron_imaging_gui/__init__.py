"""Neutron imaging reduction GUI."""

from importlib.metadata import PackageNotFoundError, version


def package_version(distribution: str, fallback: str = "unknown") -> str:
    """Read installed metadata without importing optional scientific dependencies."""
    try:
        return version(distribution) or fallback
    except PackageNotFoundError:
        return fallback


__version__ = package_version("neutron-imaging-gui")

__all__ = ["__version__"]
