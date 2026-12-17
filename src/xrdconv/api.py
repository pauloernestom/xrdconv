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


def convert(source: Source, target: Union[PathLike, BinaryIO], *,
            from_format: Optional[str] = None, to_format: Optional[str] = None,
            **options) -> Pattern:
    """Read ``source`` and write it to ``target``. Returns the pattern read."""
    pattern = read(source, format=from_format)
    write(pattern, target, format=to_format, **options)
    return pattern


def convert_many(sources: Iterable[PathLike], to_format: str,
                 out_dir: Optional[PathLike] = None, *,
                 from_format: Optional[str] = None, overwrite: bool = False,
                 **options) -> List[Path]:
    """Batch-convert files. Output names keep the stem and take the new extension."""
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
        pattern = read(src, format=from_format)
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
