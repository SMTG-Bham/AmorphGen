"""Literature reference files for ``amorphgen --analyse --reference``.

The files are installed with the package, so a reference can be named
instead of given as a path::

    amorphgen --analyse --input-dir DIR --reference a-Ga2O3
    amorphgen --list-references

Each file gives ``[low, high]`` ranges with their sources. They are starting
points: check the ranges against the cited papers before relying on a verdict.
"""
from __future__ import annotations

import os

_DIR = os.path.dirname(os.path.abspath(__file__))
_PREFIX, _SUFFIX = "reference_", ".yaml"


def list_references() -> list[str]:
    """Names of the shipped reference files, e.g. ``['a-As', 'a-Ga2O3', ...]``."""
    names = []
    for filename in os.listdir(_DIR):
        if filename.startswith(_PREFIX) and filename.endswith(_SUFFIX):
            names.append(filename[len(_PREFIX):-len(_SUFFIX)].replace("_", "-", 1))
    return sorted(names, key=str.lower)


def reference_path(name: str) -> str:
    """Path of a reference file, from a path or the name of a shipped file.

    An existing path is returned unchanged. Otherwise *name* is matched,
    ignoring case, against the shipped files: ``a-Ga2O3``, ``a_Ga2O3``,
    ``Ga2O3``, ``reference_a_Ga2O3.yaml``, or a path that ends in that file
    name (``examples/reference_a_Ga2O3.yaml``, where the files lived before
    version 1.2.1).
    """
    if os.path.isfile(name):
        return name
    key = os.path.basename(str(name)).lower()
    if key.endswith(_SUFFIX):
        key = key[:-len(_SUFFIX)]
    if key.startswith(_PREFIX):
        key = key[len(_PREFIX):]
    key = key.replace("_", "-")
    for shipped in list_references():
        low = shipped.lower()
        if key in (low, low.split("-", 1)[-1]):
            return os.path.join(_DIR, _PREFIX + shipped.replace("-", "_", 1) + _SUFFIX)
    raise FileNotFoundError(
        f"Reference '{name}' is neither a file nor a shipped reference. "
        f"Shipped: {', '.join(list_references())}.")


def load_reference(name: str) -> dict:
    """Read a reference file given by path or by the name of a shipped file."""
    import yaml
    with open(reference_path(name)) as handle:
        return yaml.safe_load(handle)


__all__ = ["list_references", "reference_path", "load_reference"]
