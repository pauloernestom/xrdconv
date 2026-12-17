"""Fit2D ``.chi`` integrated pattern.

Four header lines (title, x-axis label, y-axis label, number of points),
then ``x y`` rows.
"""

from __future__ import annotations

import numpy as np

from .._util import decode_text, numbers_in, one_line, text_head
from ..base import FormatError, FormatHandler, registry
from ..model import COUNTS, Q, TWO_THETA, Pattern, Scan, is_q_label


class Fit2DChiFormat(FormatHandler):
    name = "chi"
    description = "Fit2D CHI (integrated 1D pattern)"
    extensions = (".chi",)
    any_x_axis = True

    def sniff(self, head: bytes, filename: str = "") -> float:
        lines = text_head(head).splitlines()
        if len(lines) < 6:
            return 0.0
        n = numbers_in(lines[3])
        label = (lines[1] + " " + lines[2]).lower()
        if (n and len(n) <= 2 and numbers_in(lines[4]) and numbers_in(lines[0]) is None
                and numbers_in(lines[1]) is None
                and any(k in label for k in ("theta", "angle", "intensity", "q ("))):
            return 0.8
        return 0.4 if n and filename.lower().endswith(".chi") else 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        lines = decode_text(data).splitlines()
        rows = [numbers_in(l) for l in lines[4:]]
        rows = [r for r in rows if r and len(r) >= 2]
        if not rows:
            raise FormatError("CHI file holds no data")
        arr = np.array([r[:2] for r in rows])
        label = lines[1].strip() if len(lines) > 1 else "2Theta"
        x_label = TWO_THETA if "theta" in label.lower() else Q if is_q_label(label) else label
        p = Pattern(sample=lines[0].strip(), comment=lines[0].strip())
        p.scans.append(Scan(x=arr[:, 0], y=arr[:, 1], x_label=x_label, y_unit=COUNTS))
        return p

    def dumps(self, pattern: Pattern, scan: int = 0, **_) -> bytes:
        s = pattern.scans[scan]
        axis = "Q (Angstroms^-1)" if is_q_label(s.x_label) else "2-Theta Angle (Degrees)"
        out = [one_line(pattern.sample) or "xrdconv", axis, "Intensity", f"{len(s):6d}"]
        out += [f"  {x:.6E}  {y:.6E}" for x, y in zip(s.x, s.y)]
        return ("\n".join(out) + "\n").encode("ascii")


registry.register(Fit2DChiFormat)
