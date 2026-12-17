"""Rigaku ``.asc`` / ``.dat`` ASCII export (``*TYPE`` header).

Header and group keys are ``*KEY = VALUE``. Each group runs from ``*BEGIN``
to ``*END`` and holds ``*START``, ``*STEP`` and ``*COUNT`` followed by
comma-separated intensities. ``*EOF`` ends the file.
"""

from __future__ import annotations

from typing import Dict, List

from .._util import ang, check_equidistant, decode_text, one_line, split_numbers, text_head, try_float
from ..base import FormatError, FormatHandler, registry
from ..model import COUNTS, Pattern, Scan, Wavelength, normalize_anode


class RigakuASCFormat(FormatHandler):
    name = "rigaku_asc"
    description = "Rigaku ASC (ASCII with *TYPE header)"
    extensions = (".asc",)
    multi_scan = True

    def sniff(self, head: bytes, filename: str = "") -> float:
        t = text_head(head[:64]).lstrip("﻿")
        return 1.0 if t.startswith("*TYPE") else 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        p = Pattern()
        fh: Dict[str, str] = {}
        grp: Dict[str, str] = {}
        vals: List[float] = []
        in_grp = False
        for raw in decode_text(data).splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("*"):
                key, eq, val = line[1:].partition("=")
                key = key.strip().upper()
                if key == "BEGIN":
                    in_grp, grp, vals = True, {}, []
                elif key == "END":
                    self._finish(p, grp, vals)
                    in_grp = False
                elif key == "EOF":
                    break
                elif eq:
                    (grp if in_grp else fh)[key] = val.strip()
                continue
            if in_grp:
                vals.extend(float(t) for t in split_numbers(line))
        if not p.scans:
            raise FormatError("ASC file holds no data group")
        p.sample = fh.get("SAMPLE", "") or fh.get("FILE_COMMENT", "")
        p.comment = fh.get("FILE_COMMENT", "")
        p.metadata.update(fh)
        return p

    @staticmethod
    def _finish(p: Pattern, g: Dict[str, str], vals: List[float]) -> None:
        start, step = try_float(g.get("START")), try_float(g.get("STEP"))
        if start is None or not step or not vals:
            return
        n = int(try_float(g.get("COUNT"), len(vals)) or len(vals))
        vals = vals[:n]
        speed = try_float(g.get("SPEED"))
        st = abs(step) / speed * 60.0 if speed else None
        p.scans.append(Scan.from_step(start, step, vals, step_time=st, y_unit=COUNTS,
                                      metadata=dict(g)))
        if p.wavelength.alpha1 is None and (g.get("TARGET") or g.get("KALPHA1")):
            p.wavelength = Wavelength(
                anode=normalize_anode(g.get("TARGET")),
                alpha1=try_float(g.get("KALPHA1")), alpha2=try_float(g.get("KALPHA2")),
                beta=try_float(g.get("KBETA")),
                ratio=0.5 if g.get("KALPHA2") else None,
            )

    def dumps(self, pattern: Pattern, **_) -> bytes:
        w = pattern.wavelength.filled()
        out = [
            "*TYPE           =  Raw",
            "*CLASS          =  Diffraction",
            f"*FILE_COMMENT   =  {pattern.comment.splitlines()[0] if pattern.comment else ''}",
            f"*SAMPLE         =  {one_line(pattern.sample)}",
            f"*GROUP_COUNT    =  {len(pattern.scans)}",
        ]
        for s in pattern.scans:
            sc = s.as_counts()
            check_equidistant(sc, "Rigaku ASC")
            st = sc.step_time or 1.0
            out += [
                "*BEGIN",
                f"*TARGET         =  {w.anode or ''}",
                f"*KALPHA1        =  {w.alpha1 or 0:.5f}",
                f"*KALPHA2        =  {w.alpha2 or 0:.5f}",
                f"*KBETA          =  {w.beta or 0:.5f}",
                "*AXIS           =  2THETA",
                f"*START          =  {ang(sc.start)}",
                f"*STOP           =  {ang(sc.stop)}",
                f"*STEP           =  {ang(sc.step)}",
                f"*SPEED          =  {abs(sc.step) / st * 60.0:.4f}",
                f"*COUNT          =  {len(sc)}",
            ]
            ints = [f"{v:.6g}" for v in sc.y]
            out += [", ".join(ints[i:i + 4]) for i in range(0, len(ints), 4)]
            out.append("*END")
        out.append("*EOF")
        return ("\r\n".join(out) + "\r\n").encode("latin-1", errors="replace")


registry.register(RigakuASCFormat)
