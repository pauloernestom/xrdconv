"""Bruker / Siemens ``.uxd`` ASCII export.

``;`` starts a comment. ``_KEY=VALUE`` lines set values. A range starts at
``_DRIVE``; its intensities follow ``_COUNTS`` / ``_CPS`` (one column, x from
``_START`` and ``_STEPSIZE``) or ``_2THETACOUNTS`` / ``_2THETACPS`` (two
columns).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .._util import check_equidistant, decode_text, one_line, split_numbers, text_head, try_float, unquote, wrap_values
from ..base import FormatError, FormatHandler, registry
from ..model import COUNTS, CPS, Pattern, Scan, Wavelength, normalize_anode


class BrukerUXDFormat(FormatHandler):
    name = "uxd"
    description = "Bruker/Siemens UXD (ASCII)"
    extensions = (".uxd",)
    multi_scan = True

    def sniff(self, head: bytes, filename: str = "") -> float:
        for line in text_head(head).splitlines():
            s = line.strip()
            if not s or s.startswith(";"):
                continue
            return 1.0 if s.upper().startswith("_FILEVERSION") else 0.0
        return 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        p = Pattern()
        file_meta: Dict[str, str] = {}
        block: Optional[Dict[str, str]] = None
        values: List[float] = []
        mode: Optional[str] = None  # "1col", "2col" or "skip"
        unit = COUNTS

        def flush():
            nonlocal values, mode
            if block is not None and values and mode in ("1col", "2col"):
                st = try_float(block.get("STEPTIME"))
                if mode == "1col":
                    start = try_float(block.get("START"))
                    step = try_float(block.get("STEPSIZE"))
                    if start is None or step is None:
                        raise FormatError("UXD: _COUNTS without _START/_STEPSIZE")
                    scan = Scan.from_step(start, step, values, step_time=st, y_unit=unit)
                else:
                    arr = np.array(values[: len(values) // 2 * 2]).reshape(-1, 2)
                    x = arr[:, 0]
                    start = try_float(block.get("START"))
                    step = try_float(block.get("STEPSIZE"))
                    if start is not None and step:
                        # exports print 2-theta with few digits; when the printed
                        # angles sit on the header grid, the grid is more exact
                        grid = start + step * np.arange(x.size)
                        if np.max(np.abs(x - grid)) <= min(0.006, 0.45 * abs(step)):
                            x = grid
                    scan = Scan(x=x, y=arr[:, 1], step_time=st, y_unit=unit)
                scan.metadata.update(block)
                p.scans.append(scan)
            values = []
            mode = None

        for raw in decode_text(data).splitlines():
            line = raw.strip()
            if not line or line.startswith(";"):
                continue
            if line.startswith("_"):
                up = line.upper()
                if up.startswith("_DRIVE"):
                    flush()
                    block = {}
                if "=" in line:
                    flush() if mode else None
                    key, _, val = line[1:].partition("=")
                    target = block if block is not None else file_meta
                    target[key.strip().upper()] = unquote(val)
                    continue
                flush()
                if block is None:
                    block = {}
                tag = up[1:]
                if tag.startswith("2THETACOUNTS") or tag.startswith("2THETACPS"):
                    mode = "2col"
                    unit = CPS if "CPS" in tag else COUNTS
                elif tag.startswith("COUNT") or tag.startswith("CPS"):
                    mode = "1col"
                    unit = CPS if tag.startswith("CPS") else COUNTS
                else:  # _D-I, _2THETA-I peak lists and unknown sections
                    mode = "skip"
                continue
            if mode in ("1col", "2col"):
                toks = split_numbers(line)
                try:
                    vals = [float(t) for t in toks]
                except ValueError:
                    continue
                if mode == "2col":
                    vals = vals[:2] if len(vals) >= 2 else []
                values.extend(vals)
        flush()
        if not p.scans:
            raise FormatError("UXD file holds no intensity data")
        p.sample = file_meta.get("SAMPLE", "")
        p.comment = file_meta.get("COMMENT", "")
        p.date = " ".join(v for v in (file_meta.get("DATEMEASURED", ""),) if v)
        a1 = try_float(file_meta.get("WL1"))
        p.wavelength = Wavelength(
            anode=normalize_anode(file_meta.get("ANODE")),
            alpha1=a1, alpha2=try_float(file_meta.get("WL2")),
            beta=try_float(file_meta.get("WL3")),
            ratio=try_float(file_meta.get("WLRATIO")),
        )
        p.metadata.update(file_meta)
        return p

    def dumps(self, pattern: Pattern, **_) -> bytes:
        w = pattern.wavelength.filled()
        out = [
            "; File written by xrdconv",
            "_FILEVERSION=1",
            f"_SAMPLE='{one_line(pattern.sample)}'",
        ]
        if pattern.comment:
            out.append(f"_COMMENT='{pattern.comment.splitlines()[0]}'")
        if w.alpha1:
            out += [f"_WL1={w.alpha1:.6f}", f"_WL2={(w.alpha2 or 0):.6f}",
                    f"_WL3={(w.beta or 0):.6f}", f"_WLRATIO={(w.ratio or 0):.6f}"]
        if w.anode:
            out.append(f"_ANODE='{w.anode}'")
        for i, s in enumerate(pattern.scans, 1):
            check_equidistant(s, "UXD")
            out += [
                f"; (Data for Range number {i})",
                "_DRIVE='COUPLED'",
                f"_STEPTIME={s.step_time or 1.0:g}",
                f"_STEPSIZE={s.step:.6f}",
                "_STEPMODE='C'",
                f"_START={s.start:.6f}",
                f"_THETA={s.start / 2:.6f}",
                f"_2THETA={s.start:.6f}",
                f"_STEPCOUNT={len(s)}",
                "_CPS" if s.y_unit == CPS else "_COUNTS",
            ]
            out += wrap_values(s.y, per_line=8, width=10)
        return ("\r\n".join(out) + "\r\n").encode("latin-1", errors="replace")


registry.register(BrukerUXDFormat)
