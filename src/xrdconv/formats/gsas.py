"""GSAS powder data files: STD, ESD and FXYE flavours.

All start with an 80-character title, then a bank line::

    BANK 1 nchan nrec CONST start*100 step*100 0 0 STD|ESD

Constant-wavelength positions are in centidegrees. STD holds ten
``(I2,F6.0)`` fields per 80-column record (counter number and intensity);
ESD holds five ``(F8.0,F8.0)`` pairs (intensity, esd); FXYE holds free
``x y esd`` rows with x in centidegrees.
"""

from __future__ import annotations

import warnings
from typing import List

import numpy as np

from .._util import fit, warn_if_rounded, ang, check_equidistant, decode_text, text_head, try_float
from ..base import FormatError, FormatHandler, registry
from ..model import COUNTS, Pattern, Scan


def _fields(line: str, width: int) -> List[str]:
    line = line.rstrip("\r\n").ljust(80)
    return [line[i:i + width] for i in range(0, 80, width)]


def _bank_lines(text: str):
    lines = text.splitlines()
    for i, l in enumerate(lines):
        if l.upper().startswith("BANK"):
            return lines[0].strip(), l.split(), lines[i + 1:], lines[1:i]
    raise FormatError("GSAS file has no BANK line")


class _GSASBase(FormatHandler):
    kind = "STD"

    def sniff(self, head: bytes, filename: str = "") -> float:
        lines = text_head(head).splitlines()[:80]
        for l in lines[1:]:
            if l.upper().startswith("BANK"):
                toks = l.split()
                kind = toks[-1].upper() if len(toks) >= 10 else "STD"
                if kind == "CONS":
                    kind = "STD"
                if kind in ("STD", "ESD", "FXYE", "FXY"):
                    return 1.0 if kind.startswith(self.kind) else 0.6
                return 0.5
        return 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        title, bank, body, extra = _bank_lines(decode_text(data))
        if len(bank) < 7:
            raise FormatError("GSAS: short BANK line")
        nchan = int(bank[2])
        btype = bank[4].upper()
        if btype not in ("CONST", "CONS"):
            raise FormatError(f"GSAS bin type {btype} is not supported (constant step only)")
        start = float(bank[5]) / 100.0
        step = float(bank[6]) / 100.0
        kind = bank[9].upper() if len(bank) >= 10 else "STD"
        p = Pattern(sample=title, comment=title)
        if extra:
            p.metadata["header"] = [e.strip() for e in extra]
        body = [l for l in body if l.strip() and not l.upper().startswith("BANK")]
        if kind in ("FXYE", "FXY"):
            # keep every complete row: some writers miscount nchan in BANK
            rows = []
            for l in body:
                vals = [try_float(t) for t in l.split()[:3]]
                if len(vals) >= 2 and None not in vals:
                    rows.append(vals)
                elif rows:
                    break
            width = min(len(r) for r in rows)
            arr = np.array([r[:width] for r in rows])
            sig = arr[:, 2] if width >= 3 else None
            p.scans.append(Scan(x=arr[:, 0] / 100.0, y=arr[:, 1], sigma=sig, y_unit=COUNTS))
            return p
        y: List[float] = []
        e: List[float] = []
        for l in body:
            if kind == "ESD":
                f = _fields(l, 8)
                for a, b in zip(f[0::2], f[1::2]):
                    if a.strip():
                        y.append(float(a))
                        e.append(float(b) if b.strip() else 0.0)
            else:
                for f in _fields(l, 8):
                    if f.strip():
                        y.append(float(f[2:]) if f[2:].strip() else 0.0)
            if len(y) >= nchan:
                break
        y = y[:nchan]
        sig = np.array(e[:nchan]) if kind == "ESD" else None
        p.scans.append(Scan.from_step(start, step, y, sigma=sig, y_unit=COUNTS))
        return p

    def _bank(self, s: Scan, nrec: int, kind: str) -> str:
        return (f"BANK 1 {len(s)} {nrec} CONST {s.start * 100:.4f} {s.step * 100:.6f} 0 0 {kind}")

    def _title(self, p: Pattern) -> str:
        return (p.sample or p.comment or "xrdconv").splitlines()[0][:80].ljust(80)


class GSASStdFormat(_GSASBase):
    name = "gsas"
    description = "GSAS standard (STD) raw file"
    extensions = (".gsas", ".gs", ".raw")
    kind = "STD"

    def dumps(self, pattern: Pattern, scan: int = 0, **_) -> bytes:
        s = pattern.scans[scan].as_counts()
        check_equidistant(s, "GSAS")
        warn_if_rounded(s.y, "GSAS STD")
        y = np.rint(s.y)
        if np.any(y > 999999):
            warnings.warn("GSAS STD: intensities above 999999 were clipped", stacklevel=3)
        y = np.clip(y, 0, 999999).astype(int)
        recs = ["".join(f"{v:8d}" for v in y[i:i + 10]).ljust(80) for i in range(0, len(y), 10)]
        lines = [self._title(pattern), self._bank(s, len(recs), "STD").ljust(80)] + recs
        return ("\r\n".join(lines) + "\r\n").encode("ascii")


class GSASEsdFormat(_GSASBase):
    name = "gsas_esd"
    description = "GSAS ESD raw file (intensity and esd)"
    extensions = (".gsa", ".esd")
    kind = "ESD"

    def dumps(self, pattern: Pattern, scan: int = 0, **_) -> bytes:
        s = pattern.scans[scan]
        check_equidistant(s, "GSAS ESD")
        y, e = s.y, s.esd()
        def f8(v):
            try:
                return fit(v, 8)  # as many decimals as the 8-column field holds
            except ValueError:
                raise FormatError(f"GSAS ESD: value {v} does not fit 8 columns") from None
        pairs = [f8(a) + f8(b) for a, b in zip(y, e)]
        recs = ["".join(pairs[i:i + 5]).ljust(80) for i in range(0, len(pairs), 5)]
        lines = [self._title(pattern), self._bank(s, len(recs), "ESD").ljust(80)] + recs
        return ("\r\n".join(lines) + "\r\n").encode("ascii")


class GSASFxyeFormat(_GSASBase):
    name = "fxye"
    description = "GSAS FXYE (x in centidegrees, y, esd)"
    extensions = (".fxye",)
    kind = "FXY"

    def dumps(self, pattern: Pattern, scan: int = 0, **_) -> bytes:
        s = pattern.scans[scan]
        e = s.esd()
        rows = [f"{x * 100:14.6f} {y:14.6f} {z:14.6f}" for x, y, z in zip(s.x, s.y, e)]
        bank = (f"BANK 1 {len(s)} {len(s)} CONS {s.start * 100:.4f} {s.step * 100:.6f} 0 0 FXYE")
        lines = [self._title(pattern).rstrip(), bank] + rows
        return ("\r\n".join(lines) + "\r\n").encode("ascii")


registry.register(GSASStdFormat)
registry.register(GSASEsdFormat)
registry.register(GSASFxyeFormat)
