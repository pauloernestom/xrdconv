"""Sietronics Sieray ``.cpi``.

Line 1 ``SIETRONICS XRD SCAN``; then start, end, step, anode, wavelength,
date, step time, a description, and ``SCANDATA`` followed by one intensity
per line.
"""

from __future__ import annotations

from .._util import ang, check_equidistant, decode_text, one_line, text_head, try_float
from ..base import FormatError, FormatHandler, registry
from ..model import COUNTS, Pattern, Scan, Wavelength, normalize_anode


class SietronicsCPIFormat(FormatHandler):
    name = "cpi"
    description = "Sietronics CPI (ASCII)"
    extensions = (".cpi",)

    def sniff(self, head: bytes, filename: str = "") -> float:
        return 1.0 if text_head(head[:32]).upper().startswith("SIETRONICS XRD SCAN") else 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        lines = [l.strip() for l in decode_text(data).splitlines()]
        try:
            i = next(k for k, l in enumerate(lines) if l.upper().startswith("SCANDATA"))
        except StopIteration:
            raise FormatError("CPI: no SCANDATA line") from None
        hdr = lines[1:i]
        if len(hdr) < 3:
            raise FormatError("CPI header too short")
        start, step = try_float(hdr[0]), try_float(hdr[2])
        if start is None or not step:
            raise FormatError("CPI: bad start/step")
        vals = [float(l.split()[0]) for l in lines[i + 1:] if l and try_float(l.split()[0]) is not None]
        p = Pattern()
        anode = normalize_anode(hdr[3]) if len(hdr) > 3 else None
        a1 = try_float(hdr[4]) if len(hdr) > 4 else None
        p.wavelength = Wavelength(anode=anode, alpha1=a1)
        p.date = hdr[5] if len(hdr) > 5 else ""
        st = try_float(hdr[6]) if len(hdr) > 6 else None
        p.sample = hdr[7] if len(hdr) > 7 else ""
        p.scans.append(Scan.from_step(start, step, vals, step_time=st, y_unit=COUNTS))
        return p

    def dumps(self, pattern: Pattern, scan: int = 0, **_) -> bytes:
        s = pattern.scans[scan].as_counts()
        check_equidistant(s, "CPI")
        w = pattern.wavelength.filled()
        lines = ["SIETRONICS XRD SCAN", ang(s.start), ang(s.stop), ang(s.step),
                 w.anode or "Cu", f"{w.alpha1 or 1.54056:.5f}", pattern.date or "1-1-1900",
                 f"{s.step_time or 1.0:.3f}", one_line(pattern.sample), "SCANDATA"]
        lines += [f"{v:.6g}" for v in s.y]
        return ("\r\n".join(lines) + "\r\n").encode("latin-1", errors="replace")


registry.register(SietronicsCPIFormat)
