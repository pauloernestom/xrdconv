"""xrdconv: read, write and convert X-ray powder diffraction file formats.

Quick start::

    import xrdconv

    pattern = xrdconv.read("scan.raw")          # format detected from content
    print(pattern.summary())
    xrdconv.write(pattern, "scan.xrdml")        # format from the extension
    xrdconv.convert("scan.raw", "scan.xy")      # both in one call

Each format lives in its own module under :mod:`xrdconv.formats` and is a
:class:`~xrdconv.base.FormatHandler` subclass, so it can also be used on its
own::

    from xrdconv.formats.bruker_raw import BrukerRawFormat
    pattern = BrukerRawFormat().read("scan.raw")
"""

from __future__ import annotations

__version__ = "0.3.0"

from . import formats as _formats  # noqa: F401  (registers every format)
from .api import convert, convert_many, detect_format, list_formats, read, write
from .base import FormatError, FormatHandler, registry
from .model import (
    Pattern,
    Scan,
    Wavelength,
    energy_to_wavelength,
    q_to_two_theta,
    two_theta_to_q,
    wavelength_to_energy,
)

__all__ = [
    "FormatError",
    "FormatHandler",
    "Pattern",
    "Scan",
    "Wavelength",
    "__version__",
    "convert",
    "convert_many",
    "detect_format",
    "energy_to_wavelength",
    "list_formats",
    "q_to_two_theta",
    "read",
    "registry",
    "two_theta_to_q",
    "wavelength_to_energy",
    "write",
]
