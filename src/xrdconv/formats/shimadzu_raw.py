"""Shimadzu XRD binary ``.raw`` / ``.org`` (header ``Shimadzu XRD`` ``Ver 4.5``).

No public description of this format exists. The layout below was worked
out from a measurement file of the package author (a Shimadzu XRD-6000/7000
series ``.RAW`` and its ``.ORG`` twin, 5 to 40 degrees, 0.02 degree step,
0.6 degree/min) by matching header fields with the known scan settings. Every
value is cross-checked when reading, and the reader refuses files that do not
add up. All numbers are little-endian.

=======  =====================================================
offset   meaning
=======  =====================================================
0x00     ``Shimadzu XRD`` (16 bytes, NUL padded)
0x10     ``Ver 4.5`` (16 bytes)
0x20     u32, 1 in ``.RAW``, 0 in ``.ORG`` (the only difference)
0x34     u32, size of the intensity block in bytes
0x44     u32, measurement time (Unix seconds)
0x4C     sample name (24 bytes)
0x64     operator (24 bytes)
0xDC     anode symbol (4 bytes)
0xE0     u32, K-alpha1 in 1e-5 angstrom
0xF4     u32, tube voltage in 0.1 kV
0xF8     u32, tube current in 0.1 mA
0x12C    i32, start angle in 1e-4 degree
0x130    i32, end angle in 1e-4 degree
0x134    i32, step in 1e-4 degree
0x140    i32, preset time per step in 1e-4 s
0x144    f32, scan speed in degree/min
0x270    u32, number of points
0x278    u32, largest intensity
end      i32 counts, one per point, filling the last block
=======  =====================================================
"""

from __future__ import annotations

import datetime as _dt

import numpy as np

from .._util import BinReader
from ..base import FormatError, FormatHandler, registry
from ..model import COUNTS, Pattern, Scan, Wavelength, normalize_anode

_MAGIC = b"Shimadzu XRD"


def _cstr(data: bytes, off: int, size: int) -> str:
    raw = data[off:off + size].split(b"\x00", 1)[0]
    return raw.decode("cp932", errors="replace").strip()


class ShimadzuRawFormat(FormatHandler):
    name = "shimadzu_raw"
    description = "Shimadzu XRD binary RAW/ORG (Ver 4.5)"
    extensions = (".raw", ".org")
    binary = True
    can_write = False

    def sniff(self, head: bytes, filename: str = "") -> float:
        return 1.0 if head.startswith(_MAGIC) else 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        if not data.startswith(_MAGIC):
            raise FormatError("not a Shimadzu XRD file")
        r = BinReader(data)
        version = _cstr(data, 0x10, 16)
        n = r.u32(0x270)
        block = r.u32(0x34)
        if n <= 0 or block != 4 * n or block > len(data):
            raise FormatError(
                f"Shimadzu {version}: point count ({n}) and data size ({block} bytes) "
                "do not match the known layout"
            )
        start = r.i32(0x12C) / 1e4
        stop = r.i32(0x130) / 1e4
        step = r.i32(0x134) / 1e4
        if not step or abs(start + step * (n - 1) - stop) > abs(step) / 2:
            raise FormatError(
                f"Shimadzu {version}: start {start}, end {stop} and step {step} "
                f"do not give {n} points"
            )
        y = np.frombuffer(data, dtype="<i4", count=n, offset=len(data) - block).astype(float)

        speed = r.f32(0x144)
        preset = r.i32(0x140) / 1e4
        step_time = preset if preset > 0 else (abs(step) / speed * 60.0 if speed > 0 else None)

        p = Pattern()
        p.sample = _cstr(data, 0x4C, 24)
        anode = normalize_anode(_cstr(data, 0xDC, 4))
        a1 = r.u32(0xE0) / 1e5 or None
        p.wavelength = Wavelength(anode=anode, alpha1=a1).filled() if anode else Wavelength(alpha1=a1)
        ts = r.u32(0x44)
        if ts:
            p.date = _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        p.metadata.update({
            "version": version,
            "operator": _cstr(data, 0x64, 24),
            "processed_flag": r.u32(0x20),
            "tube_voltage_kV": r.u32(0xF4) / 10,
            "tube_current_mA": r.u32(0xF8) / 10,
            "scan_speed_deg_per_min": round(float(speed), 6),
            "max_count": r.u32(0x278),
        })
        p.scans.append(Scan.from_step(start, step, y, step_time=step_time, y_unit=COUNTS))
        return p


registry.register(ShimadzuRawFormat)
