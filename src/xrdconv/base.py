"""Base class for format handlers and the format registry."""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Sequence, Type, Union

from .model import Pattern, is_q_label

PathLike = Union[str, "os.PathLike[str]"]
Source = Union[PathLike, bytes, BinaryIO]


class FormatError(ValueError):
    """Raised when a file does not match the expected layout."""


class FormatHandler:
    """Reader and writer for one file format.

    Subclasses set the class attributes and implement :meth:`loads` (bytes to
    :class:`Pattern`) and, when writing is supported, :meth:`dumps`.
    :meth:`sniff` returns a confidence between 0 and 1 that ``head`` (the
    first bytes of a file) is in this format.
    """

    #: Short unique id, used on the command line (``--to xrdml``).
    name: str = ""
    #: Human-readable description.
    description: str = ""
    #: File extensions, lower case, with the dot. The first is the default.
    extensions: Sequence[str] = ()
    #: Whether the format is binary (affects nothing but documentation).
    binary: bool = False
    #: Whether the writer can store more than one scan per file.
    multi_scan: bool = False
    can_read: bool = True
    can_write: bool = True
    #: Whether the writer can store a Q axis. Formats that store 2-theta
    #: angles (start/step headers, angle units) leave it False, and their
    #: writer refuses patterns whose scan axis is Q.
    any_x_axis: bool = False

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        dumps = cls.__dict__.get("dumps")
        if dumps is not None and not getattr(dumps, "_checks_axis", False):
            @functools.wraps(dumps)
            def checked(self, pattern, *args, **options):
                self.check_axis(pattern)
                return dumps(self, pattern, *args, **options)
            checked._checks_axis = True  # type: ignore[attr-defined]
            cls.dumps = checked  # type: ignore[assignment]

    def check_axis(self, pattern: Pattern) -> None:
        """Raise :class:`FormatError` when this format cannot store the
        pattern's scan axis (for example Q data in a 2-theta-only format)."""
        if self.any_x_axis:
            return
        for s in pattern.scans:
            if is_q_label(s.x_label):
                q_ok = ", ".join(h.name for h in registry if h.can_write and h.any_x_axis)
                raise FormatError(
                    f"{self.name} stores 2-theta angles, but the scan axis is Q; "
                    f"write Q data as one of: {q_ok}, or convert it back with to_two_theta()")

    # -- to be implemented -------------------------------------------------
    def sniff(self, head: bytes, filename: str = "") -> float:
        """Confidence (0..1) that ``head`` belongs to this format."""
        return 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        raise NotImplementedError(f"{self.name}: reading is not supported")

    def dumps(self, pattern: Pattern, **options) -> bytes:
        raise NotImplementedError(f"{self.name}: writing is not supported")

    # -- conveniences ------------------------------------------------------
    def read(self, source: Source, **options) -> Pattern:
        """Read a path, a bytes object or a binary file object.

        ``options`` are format specific, e.g. ``block="..."`` for CIF or
        ``apply_attenuation=False`` for Rigaku files.
        """
        data, filename = _read_bytes(source)
        pattern = self.loads(data, filename, **options)
        if pattern.source_format is None:
            pattern.source_format = self.name
        return pattern

    def write(self, pattern: Pattern, target: Union[PathLike, BinaryIO], **options) -> None:
        """Write ``pattern`` to a path or a binary file object."""
        data = self.dumps(pattern, **options)
        if hasattr(target, "write"):
            target.write(data)  # type: ignore[union-attr]
        else:
            Path(target).write_bytes(data)

    def matches_extension(self, filename: str) -> bool:
        return Path(filename).suffix.lower() in self.extensions

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name!r}>"


def _read_bytes(source: Source):
    """Bytes and filename of ``source``; gzip-compressed files are unpacked
    (and a trailing ``.gz`` dropped from the name), so ``scan.ras.gz`` reads
    as ``scan.ras``."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        data, name = bytes(source), ""
    elif hasattr(source, "read"):
        data, name = source.read(), getattr(source, "name", "") or ""  # type: ignore[union-attr]
    else:
        p = Path(source)  # type: ignore[arg-type]
        data, name = p.read_bytes(), str(p)
    return gunzip(data, str(name))


def gunzip(data: bytes, filename: str = ""):
    """Unpack gzip data (repeatedly, for doubly packed files)."""
    import gzip
    import zlib

    while data[:2] == b"\x1f\x8b":
        try:
            data = gzip.decompress(data)
        except (OSError, EOFError, zlib.error) as e:
            raise FormatError(f"{filename or 'data'}: broken gzip file ({e})") from None
        if filename.lower().endswith((".gz", ".gzip")):
            filename = filename.rsplit(".", 1)[0]
    return data, filename


class Registry:
    """Keeps every known :class:`FormatHandler`, finds one by name or content."""

    def __init__(self) -> None:
        self._handlers: Dict[str, FormatHandler] = {}

    def register(self, handler: Union[FormatHandler, Type[FormatHandler]]) -> FormatHandler:
        h = handler() if isinstance(handler, type) else handler
        if not h.name:
            raise ValueError("format handler needs a name")
        self._handlers[h.name] = h
        return h

    def __contains__(self, name: str) -> bool:
        return name in self._handlers

    def __iter__(self):
        return iter(self._handlers.values())

    def names(self) -> List[str]:
        return list(self._handlers)

    def get(self, name: str) -> FormatHandler:
        key = name.lower().lstrip(".")
        if key in self._handlers:
            return self._handlers[key]
        for h in self._handlers.values():
            if "." + key in h.extensions:
                return h
        raise KeyError(
            f"unknown format {name!r}; known: {', '.join(sorted(self._handlers))}"
        )

    def for_writing(self, name_or_filename: str) -> FormatHandler:
        """Writer by format name, or by the extension of a filename."""
        try:
            h = self.get(name_or_filename)
        except KeyError:
            ext = Path(name_or_filename).suffix.lower()
            cands = [h for h in self if ext in h.extensions and h.can_write]
            if not cands:
                raise KeyError(f"no writer for {name_or_filename!r}") from None
            # prefer a handler whose *default* extension is this one
            cands.sort(key=lambda h: h.extensions.index(ext))
            h = cands[0]
        if not h.can_write:
            raise KeyError(f"format {h.name!r} cannot be written")
        return h

    def detect(self, head: bytes, filename: str = "") -> FormatHandler:
        """Return the reader that fits ``head`` best."""
        best: Optional[FormatHandler] = None
        best_score = 0.0
        for h in self:
            if not h.can_read:
                continue
            try:
                score = h.sniff(head, filename)
            except Exception:  # sniffers must never break detection
                score = 0.0
            if filename and h.matches_extension(filename):
                score += 0.05
            if score > best_score:
                best, best_score = h, score
        if best is None or best_score < 0.1:
            raise FormatError(f"cannot recognise the format of {filename or 'data'}")
        return best


registry = Registry()
