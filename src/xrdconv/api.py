"""High-level functions: read, write, convert."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, Iterable, List, Optional, Union

from .base import FormatHandler, PathLike, Source, _read_bytes, registry
from .model import Pattern


def detect_format(source: Source) -> FormatHandler:
    """Return the handler that recognises ``source`` (path, bytes or file)."""
    data, filename = _read_bytes(source)
    return registry.detect(data[:8192], filename)


def read(source: Source, format: Optional[str] = None, **options) -> Pattern:
    """Read a diffraction file.

    Args:
        source: path, bytes or binary file object.
        format: format name (see :func:`list_formats`); detected when omitted.
        options: format-specific reader options (ignored by other formats).
    """
    data, filename = _read_bytes(source)
    handler = registry.get(format) if format else registry.detect(data[:8192], filename)
    pattern = handler.loads(data, filename, **options)
    pattern.source_format = handler.name
    return pattern


def write(pattern: Pattern, target: Union[PathLike, BinaryIO],
          format: Optional[str] = None, **options) -> FormatHandler:
    """Write ``pattern``; the format comes from ``format`` or the file extension.

    Writer options (for example ``scan=1`` or ``header=True`` for XY) are
    passed through. Returns the handler used.
    """
    if format:
        handler = registry.for_writing(format)
    else:
        name = getattr(target, "name", target)
        if not isinstance(name, (str, Path)):
            raise ValueError("format is required when writing to a file object")
        handler = registry.for_writing(str(name))
    handler.write(pattern, target, **options)
    return handler


def _axis(pattern: Pattern, x_axis: str, wavelength: Optional[float],
          energy: Optional[float]) -> Pattern:
    """Apply the ``x_axis`` choice of :func:`convert`."""
    axis = (x_axis or "2theta").lower().replace("-", "").replace(" ", "")
    if axis in ("q",):
        return pattern.to_q(wavelength, energy=energy)
    if axis in ("2theta", "twotheta", "2th"):
        if wavelength is not None or energy is not None:
            raise ValueError("wavelength and energy are used only with x_axis='q'")
        return pattern
    raise ValueError(f"x_axis must be '2theta' or 'q', not {x_axis!r}")


def _background(pattern: Pattern, background: Optional[dict]) -> Pattern:
    """Apply the ``background`` choice of :func:`convert` (before any Q conversion)."""
    if not background:
        return pattern
    from .background import remove_background
    return remove_background(pattern, **background)[0]


def convert(source: Source, target: Union[PathLike, BinaryIO], *,
            from_format: Optional[str] = None, to_format: Optional[str] = None,
            x_axis: str = "2theta", wavelength: Optional[float] = None,
            energy: Optional[float] = None, background: Optional[dict] = None,
            **options) -> Pattern:
    """Read ``source`` and write it to ``target``. Returns the pattern written.

    With ``x_axis="q"`` the scan axis is converted from 2-theta to
    ``Q = 4 pi sin(theta) / lambda`` (1/angstrom), using the file's own
    wavelength unless ``wavelength`` (angstrom) or ``energy`` (keV) is given.
    Q can be written to the text formats (xy, xye, csv), chi and xlsx.

    ``background`` subtracts a background first: a dict of
    :func:`~xrdconv.background.remove_background` arguments, for example
    ``{"method": "snip"}`` or ``{"points": [12, 30, 55], "order": 3}``
    (points in 2-theta, the file's own axis).
    """
    pattern = _background(read(source, format=from_format), background)
    pattern = _axis(pattern, x_axis, wavelength, energy)
    write(pattern, target, format=to_format, **options)
    return pattern


def convert_many(sources: Iterable[PathLike], to_format: str,
                 out_dir: Optional[PathLike] = None, *,
                 from_format: Optional[str] = None, overwrite: bool = False,
                 x_axis: str = "2theta", wavelength: Optional[float] = None,
                 energy: Optional[float] = None, background: Optional[dict] = None,
                 **options) -> List[Path]:
    """Batch-convert files. Output names keep the stem and take the new extension.

    ``x_axis``, ``wavelength``, ``energy`` and ``background`` work as in :func:`convert`.
    """
    handler = registry.for_writing(to_format)
    ext = handler.extensions[0]
    written: List[Path] = []
    for src in sources:
        src = Path(src)
        dest_dir = Path(out_dir) if out_dir else src.parent
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / (src.stem + ext)
        if dest.resolve() == src.resolve() or (dest.exists() and not overwrite):
            raise FileExistsError(f"{dest} exists (pass overwrite=True)")
        pattern = _background(read(src, format=from_format), background)
        pattern = _axis(pattern, x_axis, wavelength, energy)
        handler.write(pattern, dest, **options)
        written.append(dest)
    return written


def list_formats() -> List[dict]:
    """Describe every registered format."""
    return [
        {
            "name": h.name,
            "description": h.description,
            "extensions": list(h.extensions),
            "read": h.can_read,
            "write": h.can_write,
            "binary": h.binary,
            "multi_scan": h.multi_scan,
        }
        for h in registry
    ]
