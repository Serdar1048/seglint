"""The one place that picks a TOML reader: stdlib ``tomllib`` on Python 3.11+, the ``tomli``
backport on Python 3.10 (a core dependency there, see pyproject.toml). Import it from here:

    from seglint._toml import tomllib
"""

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

__all__ = ["tomllib"]
