"""MDI Jade ``.mdi`` ASCII.

Line 1 is a free comment. Line 2 holds ``start step steptime anode
wavelength end npoints``. Intensities follow, several per line.
"""

from __future__ import annotations

from .._util import ang, check_equidistant, decode_text, is_number, split_numbers, text_head, try_float, wrap_values
from ..base import FormatError, FormatHandler, registry
from ..model import COUNTS, Pattern, Scan, Wavelength, normalize_anode


def _parse_line2(line: str):
    toks = line.split()
    if len(toks) < 7 or is_number(toks[3]) or not all(is_number(t) for t in toks[:3] + toks[4:7]):
        return None
    start, step, st = (float(t) for t in toks[:3])
    a1, end, n = float(toks[4]), float(toks[5]), int(float(toks[6]))
    return start, step, st, toks[3], a1, end, n


class JadeMDIFormat(FormatHandler):
    name = "mdi"
    description = "MDI Jade MDI (ASCII)"
    extensions = (".mdi",)

    def sniff(self, head: bytes, filename: str = "") -> float:
        lines = text_head(head).splitlines()
        if len(lines) >= 3 and _parse_line2(lines[1]):
            return 0.8
        return 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        lines = decode_text(data).splitlines()
        if len(lines) < 3:
            raise FormatError("MDI file too short")
        h = _parse_line2(lines[1])
        if not h:
            raise FormatError("MDI: unrecognised second line")
        start, step, st, anode, a1, end, n = h
        vals = []
        for l in lines[2:]:
            vals.extend(float(t) for t in split_numbers(l) if is_number(t))
        vals = vals[:n]
        p = Pattern(comment=lines[0].strip(), sample=lines[0].strip())
        p.wavelength = Wavelength(anode=normalize_anode(anode), alpha1=a1 or None)
        p.scans.append(Scan.from_step(start, step, vals, step_time=st or None, y_unit=COUNTS))
        return p

    def dumps(self, pattern: Pattern, scan: int = 0, **_) -> bytes:
        s = pattern.scans[scan].as_counts()
        check_equidistant(s, "MDI")
        w = pattern.wavelength.filled()
        anode = (w.anode or "CU").upper()
        title = (pattern.sample or pattern.comment or "xrdconv").splitlines()[0]
        lines = [title,
                 f"{ang(s.start)} {ang(s.step)} {s.step_time or 1.0:.2f} {anode} "
                 f"{w.alpha1 or 1.540562:.6f} {ang(s.stop)} {len(s)}"]
        lines += wrap_values(s.y, per_line=8, width=10)
        return ("\r\n".join(lines) + "\r\n").encode("latin-1", errors="replace")


registry.register(JadeMDIFormat)
