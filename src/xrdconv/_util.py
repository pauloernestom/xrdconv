"""Small helpers shared by the format modules."""

from __future__ import annotations

import re
import struct
from typing import Iterable, List, Optional, Sequence

import numpy as np

_NUM_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?$")


def decode_text(data: bytes, encodings: Sequence[str] = ("utf-8-sig", "cp932", "latin-1")) -> str:
    """Decode bytes trying several encodings; latin-1 never fails."""
    for enc in encodings:
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def text_head(head: bytes) -> str:
    return head.decode("latin-1", errors="replace")


def is_number(tok: str) -> bool:
    return bool(_NUM_RE.match(tok.strip()))


def to_float(tok: str) -> float:
    return float(tok.strip().replace("D", "E").replace("d", "e"))


def try_float(tok, default: Optional[float] = None) -> Optional[float]:
    try:
        return to_float(str(tok))
    except (TypeError, ValueError):
        return default


def split_numbers(line: str) -> List[str]:
    """Split on whitespace, commas, semicolons and tabs."""
    return [t for t in re.split(r"[\s,;|]+", line.strip()) if t]


def numbers_in(line: str) -> Optional[List[float]]:
    """All tokens of ``line`` as floats, or ``None`` if any is not a number."""
    toks = split_numbers(line)
    if not toks or not all(is_number(t) for t in toks):
        return None
    return [to_float(t) for t in toks]


def unquote(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        return s[1:-1]
    return s


def ang(v: float, min_decimals: int = 4, max_decimals: int = 7) -> str:
    """Angle text with enough decimals to keep the value (e.g. a 0.0155922 step)."""
    s = f"{v:.{max_decimals}f}"
    head, _, dec = s.partition(".")
    dec = dec.rstrip("0").ljust(min_decimals, "0")
    return f"{head}.{dec}"


def fit(v: float, width: int = 8) -> str:
    """Right-aligned number with as many decimals as fit in ``width`` characters."""
    for d in range(6, -1, -1):
        s = f"{v:{width}.{d}f}"
        if len(s) <= width:
            return s
    raise ValueError(f"{v} does not fit in {width} characters")


def one_line(s: str) -> str:
    """First non-empty line of ``s``, for single-line header fields."""
    for line in (s or "").splitlines():
        if line.strip():
            return line.strip()
    return ""


def fmt(v: float, decimals: int = 4) -> str:
    return f"{v:.{decimals}f}"


def fmt_intensity(v: float) -> str:
    """Integers stay integers; others get up to 6 significant decimals."""
    if np.isfinite(v) and float(v).is_integer():
        return str(int(v))
    return f"{v:.6g}"


def wrap_values(values: Iterable[float], per_line: int = 8, width: int = 10,
                formatter=fmt_intensity, sep: str = "") -> List[str]:
    vals = [formatter(v).rjust(width) for v in values]
    return [sep.join(vals[i:i + per_line]) for i in range(0, len(vals), per_line)]


def warn_if_rounded(y, fmt_name: str) -> None:
    """Warn when a whole-count format will change non-integer intensities."""
    import warnings

    y = np.asarray(y, dtype=float)
    if y.size and np.max(np.abs(y - np.rint(y))) > 1e-6:
        warnings.warn(f"{fmt_name} stores whole counts: intensities were rounded "
                      "(normalised or fractional data lose precision)", stacklevel=4)


def check_equidistant(scan, fmt_name: str) -> None:
    from .base import FormatError

    if not scan.is_equidistant():
        raise FormatError(
            f"{fmt_name} stores an equidistant grid, but this scan has uneven steps"
        )


# -- binary --------------------------------------------------------------

class BinReader:
    """Little-endian reader with explicit offsets."""

    def __init__(self, data: bytes) -> None:
        self.data = data

    def _get(self, fmt: str, off: int):
        size = struct.calcsize(fmt)
        if off < 0 or off + size > len(self.data):
            from .base import FormatError

            raise FormatError(f"file truncated: needs bytes {off}..{off + size}")
        return struct.unpack_from(fmt, self.data, off)[0]

    def u8(self, off: int) -> int: return self._get("<B", off)
    def u16(self, off: int) -> int: return self._get("<H", off)
    def u32(self, off: int) -> int: return self._get("<I", off)
    def i32(self, off: int) -> int: return self._get("<i", off)
    def f32(self, off: int) -> float: return self._get("<f", off)
    def f64(self, off: int) -> float: return self._get("<d", off)

    def str(self, off: int, n: int) -> str:
        if off + n > len(self.data):
            n = max(0, len(self.data) - off)
        raw = self.data[off:off + n].split(b"\x00", 1)[0]
        return raw.decode("latin-1").strip()

    def f32_array(self, off: int, n: int) -> np.ndarray:
        end = off + 4 * n
        if end > len(self.data):
            from .base import FormatError

            raise FormatError("file truncated in the intensity data")
        return np.frombuffer(self.data, dtype="<f4", count=n, offset=off).astype(float)


class BinWriter:
    """Fixed-size little-endian buffer written at explicit offsets."""

    def __init__(self, size: int) -> None:
        self.buf = bytearray(size)

    def put(self, fmt: str, off: int, value) -> None:
        struct.pack_into(fmt, self.buf, off, value)

    def u8(self, off, v): self.put("<B", off, int(v))
    def u16(self, off, v): self.put("<H", off, int(v))
    def u32(self, off, v): self.put("<I", off, int(v))
    def f32(self, off, v): self.put("<f", off, float(v))
    def f64(self, off, v): self.put("<d", off, float(v))

    def str(self, off: int, n: int, s: str) -> None:
        raw = (s or "").encode("latin-1", errors="replace")[:n]
        self.buf[off:off + len(raw)] = raw

    def bytes(self) -> bytes:
        return bytes(self.buf)
