"""Rietveld-program inputs with a ``start step stop`` header.

* ``riet7`` – LHPM-Rietica / Riet7 ``.dat``: comment lines, then
  ``start step stop``, then intensities, several per line.
* ``dbws`` – DBWS ``.dbw``: first line ``(3F8.2, A48)`` start, step, stop and
  a title, then intensities.
* ``xdd`` – Fourya/XFIT/Koalariet/TOPAS ``.xdd``: optional ``/* comment */``,
  then ``start step stop [step-time]`` and intensities.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .._util import ang, check_equidistant, decode_text, fit, numbers_in, one_line, text_head, wrap_values
from ..base import FormatError, FormatHandler, registry
from ..model import COUNTS, Pattern, Scan


def _sss(nums: Optional[List[float]]) -> bool:
    """True when nums look like start, step, stop with an integer point count."""
    if not nums or len(nums) < 3:
        return False
    start, step, stop = nums[:3]
    if step <= 0 or stop <= start:
        return False
    n = (stop - start) / step + 1
    return n >= 4 and abs(n - round(n)) < 1e-2


def _parse(lines: List[str]) -> Tuple[List[str], float, float, float, List[float], Optional[float]]:
    comments: List[str] = []
    for i, l in enumerate(lines):
        nums = numbers_in(l)
        if _sss(nums):
            start, step, stop = nums[:3]
            st = nums[3] if len(nums) > 3 else None
            vals: List[float] = []
            for d in lines[i + 1:]:
                n = numbers_in(d)
                if n is None:
                    if vals:
                        break
                    continue
                vals.extend(n)
            npts = int(round((stop - start) / step)) + 1
            return comments, start, step, stop, vals[:npts], st
        if l.strip():
            comments.append(l.strip())
        if i > 10:
            break
    raise FormatError("no 'start step stop' header line found")


class Riet7Format(FormatHandler):
    name = "riet7"
    description = "Riet7 / LHPM-Rietica DAT"
    extensions = (".dat",)

    def sniff(self, head: bytes, filename: str = "") -> float:
        lines = text_head(head).splitlines()[:7]
        for i, l in enumerate(lines[:6]):
            nums = numbers_in(l)
            if _sss(nums):
                nxt = numbers_in(lines[i + 1]) if i + 1 < len(lines) else None
                if nxt is not None and len(nxt) != len(nums) and len(nxt) >= 4:
                    return 0.55
        return 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        com, start, step, _stop, vals, st = _parse(decode_text(data).splitlines())
        p = Pattern(comment="\n".join(com), sample=com[0] if com else "")
        p.scans.append(Scan.from_step(start, step, vals, step_time=st, y_unit=COUNTS))
        return p

    def dumps(self, pattern: Pattern, scan: int = 0, **_) -> bytes:
        s = pattern.scans[scan].as_counts()
        check_equidistant(s, self.name)
        lines = [one_line(pattern.sample) or "xrdconv",
                 f"{ang(s.start):>12}{ang(s.step):>12}{ang(s.stop):>12}"]
        lines += wrap_values(s.y, per_line=8, width=10)
        return ("\r\n".join(lines) + "\r\n").encode("latin-1", errors="replace")


class DBWSFormat(Riet7Format):
    name = "dbws"
    description = "DBWS data file"
    extensions = (".dbw", ".rit", ".neu")

    def sniff(self, head: bytes, filename: str = "") -> float:
        first = text_head(head).splitlines()[:1]
        if not first:
            return 0.0
        l = first[0]
        try:
            start, step, stop = (float(l[i:i + 8]) for i in (0, 8, 16))
        except ValueError:
            return 0.0
        # the 8-column fields round the step, so the point count is approximate
        if step <= 0 or stop <= start or (stop - start) / step < 3:
            return 0.0
        nxt = text_head(head).splitlines()[1:2]
        return 0.5 if nxt and numbers_in(nxt[0]) else 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        lines = decode_text(data).splitlines()
        if not lines:
            raise FormatError("empty DBWS file")
        try:
            start, step, stop = (float(lines[0][i:i + 8]) for i in (0, 8, 16))
        except ValueError as e:
            raise FormatError("DBWS: bad first line") from e
        title = lines[0][24:].strip()
        vals: List[float] = []
        for l in lines[1:]:
            n = numbers_in(l)
            if n:
                vals.extend(n)
        npts = int(round((stop - start) / step)) + 1
        # step is rounded to 8 columns: trust the values present when close
        if abs(len(vals) - npts) <= max(2, 0.02 * npts):
            npts = len(vals)
        vals = vals[:npts]
        p = Pattern(sample=title, comment=title)
        x = np.linspace(start, stop, len(vals)) if len(vals) > 1 else np.array([start])
        p.scans.append(Scan(x=x, y=vals, y_unit=COUNTS))
        return p

    def dumps(self, pattern: Pattern, scan: int = 0, **_) -> bytes:
        s = pattern.scans[scan].as_counts()
        check_equidistant(s, "DBWS")
        try:
            head = f"{fit(s.start)}{fit(s.step)}{fit(s.stop)}{one_line(pattern.sample)[:48]}"
        except ValueError as e:
            raise FormatError(f"DBWS: {e}") from None
        lines = [head] + wrap_values(s.y, per_line=8, width=10)
        return ("\r\n".join(lines) + "\r\n").encode("latin-1", errors="replace")


class XDDFormat(Riet7Format):
    name = "xdd"
    description = "XDD (Fourya / XFIT / Koalariet / TOPAS)"
    extensions = (".xdd",)

    def sniff(self, head: bytes, filename: str = "") -> float:
        t = text_head(head)
        if t.lstrip().startswith("/*"):
            end = t.find("*/")
            if end < 0:
                return 0.0
            rest = t[end + 2:].splitlines()
            rest = [r for r in rest if r.strip()][:1]
            return 0.7 if rest and _sss(numbers_in(rest[0])) else 0.0
        return 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        text = decode_text(data)
        comment = ""
        s = text.lstrip()
        if s.startswith("/*"):
            end = s.find("*/")
            comment = s[2:end].strip()
            text = s[end + 2:]
        _c, start, step, _stop, vals, st = _parse(text.splitlines())
        p = Pattern(comment=comment, sample=comment.splitlines()[0] if comment else "")
        p.scans.append(Scan.from_step(start, step, vals, step_time=st, y_unit=COUNTS))
        return p

    def dumps(self, pattern: Pattern, scan: int = 0, **_) -> bytes:
        s = pattern.scans[scan].as_counts()
        check_equidistant(s, "XDD")
        lines = [f"/* {one_line(pattern.sample) or 'xrdconv'} */",
                 f"{ang(s.start)} {ang(s.step)} {ang(s.stop)} {s.step_time or 1.0:g}"]
        lines += wrap_values(s.y, per_line=8, width=10)
        return ("\r\n".join(lines) + "\r\n").encode("latin-1", errors="replace")


registry.register(Riet7Format)
registry.register(DBWSFormat)
registry.register(XDDFormat)
