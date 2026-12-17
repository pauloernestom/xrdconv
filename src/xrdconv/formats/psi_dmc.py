"""PSI DMC / HRPT neutron powder data (``.dat``).

Line 1 is a title, line 2 holds ``lambda=...`` and other ``key=value``
items, line 3 starts with ``start step stop monitor``. Then come the counts,
ten per line, followed by the same number of esd values.
"""

from __future__ import annotations

import re
from typing import List

import numpy as np

from .._util import decode_text, is_number, text_head, try_float
from ..base import FormatError, FormatHandler, registry
from ..model import COUNTS, Pattern, Scan, Wavelength


def _head3(lines: List[str]):
    if len(lines) < 4 or "lambda" not in lines[1].lower():
        return None
    toks = lines[2].replace(",", " ").split()
    if len(toks) < 3 or not all(is_number(t) for t in toks[:3]):
        return None
    start, step, stop = (float(t) for t in toks[:3])
    if step <= 0 or stop <= start:
        return None
    return start, step, stop


class PsiDmcFormat(FormatHandler):
    name = "psi_dmc"
    description = "PSI DMC / HRPT neutron powder data"
    extensions = (".dat",)
    can_write = False

    def sniff(self, head: bytes, filename: str = "") -> float:
        return 0.8 if _head3(text_head(head).splitlines()) else 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        lines = decode_text(data).splitlines()
        h = _head3(lines)
        if not h:
            raise FormatError("not a PSI DMC file")
        start, step, stop = h
        n = int(round((stop - start) / step)) + 1
        vals: List[float] = []
        for l in lines[3:]:
            toks = l.split()
            if not toks or not all(is_number(t) for t in toks):
                break
            vals.extend(float(t) for t in toks)
        if len(vals) < n:
            raise FormatError(f"PSI DMC: expected {n} counts, found {len(vals)}")
        sigma = np.array(vals[n:2 * n]) if len(vals) >= 2 * n else None
        m = re.search(r"lambda\s*=\s*([\d.]+)", lines[1], re.I)
        p = Pattern(sample=lines[0].strip(), comment=lines[1].strip())
        if m:
            p.wavelength = Wavelength(alpha1=float(m.group(1)))
        p.metadata["radiation"] = "neutron"
        mon = lines[2].replace(",", " ").split()
        if len(mon) > 3 and try_float(mon[3].rstrip(".")) is not None:
            p.metadata["monitor"] = try_float(mon[3].rstrip("."))
        p.scans.append(Scan.from_step(start, step, vals[:n], sigma=sigma, y_unit=COUNTS))
        return p


registry.register(PsiDmcFormat)
