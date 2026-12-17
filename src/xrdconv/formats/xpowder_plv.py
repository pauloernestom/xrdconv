"""XPowder ``.plv`` (J. D. Martin, Universidad de Granada).

Two layouts exist, both plain text with CR LF line ends:

* Legacy: line 1 a title (often quoted), line 2 the start angle, line 3 the
  step, line 4 the wavelength, then one intensity per line.
* Ver. 2.0 / 3.0: line 1 ``XPowder diffraction software. PLV file format
  Ver. N``, ``Key= value`` header lines (start, end, step, step time, anode,
  wavelengths), padding lines up to line 49, a ``Data`` line, then either one
  intensity per line (positions from the header) or ``2theta intensity`` pairs.
"""

from __future__ import annotations

from typing import Dict, List

from .._util import ang, check_equidistant, decode_text, fmt_intensity, one_line, text_head, try_float
from ..base import FormatError, FormatHandler, registry
from ..model import COUNTS, Pattern, Scan, Wavelength, guess_anode, normalize_anode

_MAGIC = "XPOWDER DIFFRACTION SOFTWARE"


def _key(k: str) -> str:
    return " ".join(k.lower().split())


class XPowderPLVFormat(FormatHandler):
    name = "plv"
    description = "XPowder PLV (legacy, Ver. 2.0 and 3.0)"
    extensions = (".plv",)

    def sniff(self, head: bytes, filename: str = "") -> float:
        text = text_head(head[:4096])
        if text.upper().startswith(_MAGIC):
            return 1.0
        if not filename.lower().endswith(".plv"):
            return 0.0
        lines = text.splitlines()
        if len(lines) > 5 and all(try_float(l) is not None for l in lines[1:5]):
            return 0.8  # legacy layout: title, start, step, wavelength, data
        return 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        lines = [l.strip() for l in decode_text(data).splitlines()]
        if not lines:
            raise FormatError("PLV: empty file")
        if lines[0].upper().startswith(_MAGIC):
            return self._load_versioned(lines)
        return self._load_legacy(lines)

    # -- legacy --------------------------------------------------------------
    def _load_legacy(self, lines: List[str]) -> Pattern:
        if len(lines) < 5:
            raise FormatError("PLV: legacy header too short")
        start, step, lam = (try_float(l) for l in lines[1:4])
        if start is None or not step:
            raise FormatError("PLV: bad start/step")
        y = [try_float(l) for l in lines[4:] if l]
        if any(v is None for v in y):
            raise FormatError("PLV: non-numeric intensity")
        p = Pattern()
        p.sample = lines[0].strip('"').strip()
        if lam:
            p.wavelength = Wavelength(anode=guess_anode(lam), alpha1=lam)
        p.metadata["plv_version"] = "legacy"
        p.scans.append(Scan.from_step(start, step, y, y_unit=COUNTS))
        return p

    # -- Ver. 2.0 / 3.0 --------------------------------------------------------
    def _load_versioned(self, lines: List[str]) -> Pattern:
        try:
            i = next(k for k, l in enumerate(lines) if l.lower() == "data")
        except StopIteration:
            raise FormatError("PLV: no Data line") from None
        hdr: Dict[str, str] = {}
        for l in lines[1:i]:
            k, sep, v = l.partition("=")
            if sep and k.strip():
                hdr[_key(k)] = v.strip()
        rows = [l.split() for l in lines[i + 1:] if l]
        try:
            nums = [[float(t) for t in r] for r in rows]
        except ValueError:
            raise FormatError("PLV: non-numeric data line") from None
        step_time = try_float(hdr.get("integration time(sec)") or hdr.get("scan step time(sec)") or "")
        if nums and all(len(r) >= 2 for r in nums):
            scan = Scan(x=[r[0] for r in nums], y=[r[1] for r in nums], step_time=step_time, y_unit=COUNTS)
        else:
            start = try_float(hdr.get("start 2-theta scan", ""))
            step = try_float(hdr.get("step size", ""))
            if start is None or not step:
                raise FormatError("PLV: header has no start/step for single-column data")
            scan = Scan.from_step(start, step, [r[0] for r in nums], step_time=step_time, y_unit=COUNTS)
        p = Pattern(scans=[scan])
        p.metadata["plv_version"] = lines[0].rsplit("Ver.", 1)[-1].strip() if "Ver." in lines[0] else ""
        p.metadata.update(hdr)
        p.sample = hdr.get("sample", "")
        p.date = " ".join(v for v in (hdr.get("date", ""), hdr.get("time", "")) if v)
        ratio_key = "ka2/ka1 ratio" if "ka2/ka1 ratio" in hdr else "ka1/ka2 ratio"
        p.wavelength = Wavelength(
            anode=normalize_anode(hdr.get("anode")),
            alpha1=try_float(hdr.get("k-alpha 1", "")),
            alpha2=try_float(hdr.get("k-alpha 2", "")),
            beta=try_float(hdr.get("k-beta", "")),
            ratio=try_float(hdr.get(ratio_key, "")),
        )
        return p

    def dumps(self, pattern: Pattern, scan: int = 0, **_) -> bytes:
        """Write Ver. 3.0 with ``2theta intensity`` pairs."""
        s = pattern.scans[scan].as_counts()
        check_equidistant(s, "PLV")
        w = pattern.wavelength.filled()
        date, _, time = (pattern.date or "").partition(" ")
        hdr = [
            "XPowder diffraction software. PLV file format Ver. 3.0",
            f"Sample= {one_line(pattern.sample)}",
            "Site= ",
            "User= ",
            f"Date= {date}",
            f"Time= {time}",
            f"Start 2-theta scan= {ang(s.start, 3)}",
            f"End 2-theta scan= {ang(s.stop, 3)}",
            f"Step size= {ang(s.step, 3)}",
            "Scan mode= Continuous",
            f"Integration time(sec)= {s.step_time or 1.0:g}",
            f"Anode= {w.anode or ''}",
            "Filter= None",
            "Monochromator= ",
            f"K-Alpha 1= {w.alpha1 or 0:.5f}",
            f"K-Alpha 2= {w.alpha2 or 0:.5f}",
            f"Ka2/Ka1 Ratio= {w.ratio if w.ratio is not None else 0.5:g}",
            f"K-Beta= {w.beta or 0:.5f}",
            "Automatic sampler changer= NO",
            "Single Gobel mirror= NO",
            "Divergence slit= ",
            "Receiving slit= ",
            "Generator voltage(Kv)= ",
            "Tube currrent(mA)= ",  # sic: the spelling XPowder uses
            f"Maximun counts= {fmt_intensity(float(s.y.max())) if len(s) else 0}",
        ]
        hdr += [f"Line {n:4d}" for n in range(26, 50)]
        hdr.append("Data")
        hdr += [f"{ang(x, 3, 6):>8} {fmt_intensity(y):>10}" for x, y in zip(s.x, s.y)]
        return ("\r\n".join(hdr) + "\r\n").encode("latin-1", errors="replace")


registry.register(XPowderPLVFormat)
