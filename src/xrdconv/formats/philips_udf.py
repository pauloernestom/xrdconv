"""Philips ``.udf`` ASCII (PC-APD user data file).

Header lines are ``Key,Value,/``. ``DataAngleRange`` holds start and end,
``ScanStepSize`` the step. The line ``RawScan`` starts the integer counts,
comma separated; the last value ends with ``/``.
"""

from __future__ import annotations

from typing import Dict, List

from .._util import warn_if_rounded, ang, check_equidistant, decode_text, one_line, text_head, try_float
from ..base import FormatError, FormatHandler, registry
from ..model import COUNTS, Pattern, Scan, Wavelength, normalize_anode


class PhilipsUDFFormat(FormatHandler):
    name = "philips_udf"
    description = "Philips UDF (ASCII)"
    extensions = (".udf",)

    def sniff(self, head: bytes, filename: str = "") -> float:
        t = text_head(head[:4096])
        if t.lstrip().startswith("SampleIdent"):
            return 1.0
        return 0.6 if "RawScan" in t and "DataAngleRange" in t else 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        hdr: Dict[str, str] = {}
        vals: List[float] = []
        in_data = False
        for raw in decode_text(data).splitlines():
            line = raw.strip()
            if not line:
                continue
            if not in_data:
                if line == "RawScan":
                    in_data = True
                    continue
                key, _, rest = line.partition(",")
                rest = rest.rstrip()
                if rest.endswith("/"):
                    rest = rest[:-1]
                hdr[key.strip()] = rest.strip().rstrip(",").strip()
                continue
            done = "/" in line
            for tok in line.replace("/", " ").replace(",", " ").split():
                vals.append(float(tok))
            if done:
                break
        if not vals:
            raise FormatError("UDF file holds no RawScan data")
        rng = [try_float(v) for v in hdr.get("DataAngleRange", "").split(",")]
        start = rng[0] if rng and rng[0] is not None else None
        step = try_float(hdr.get("ScanStepSize"))
        if start is None or not step:
            raise FormatError("UDF: missing DataAngleRange or ScanStepSize")
        p = Pattern(sample=hdr.get("SampleIdent", ""),
                    comment=" ".join(v for v in (hdr.get("Title1", ""), hdr.get("Title2", "")) if v))
        anode = normalize_anode(hdr.get("AnodeMaterial", "")) or None
        a1 = try_float(hdr.get("LabdaAlpha1"))
        a2 = try_float(hdr.get("LabdaAlpha2"))
        p.wavelength = Wavelength(anode=anode, alpha1=a1, alpha2=a2,
                                  beta=try_float(hdr.get("LabdaBeta")),
                                  ratio=try_float(hdr.get("RatioAlpha21")))
        p.metadata.update(hdr)
        p.scans.append(Scan.from_step(start, step, vals, y_unit=COUNTS,
                                      step_time=try_float(hdr.get("ScanStepTime"))))
        return p

    def dumps(self, pattern: Pattern, scan: int = 0, **_) -> bytes:
        s = pattern.scans[scan].as_counts()
        check_equidistant(s, "UDF")
        w = pattern.wavelength.filled()
        lines = [
            f"SampleIdent,{one_line(pattern.sample)} ,/",
            f"Title1,{pattern.comment.splitlines()[0] if pattern.comment else ''} ,/",
            "Title2, ,/",
            f"AnodeMaterial,{w.anode or ''},/",
            f"LabdaAlpha1,{w.alpha1 or 0:.5f},/",
            f"LabdaAlpha2,{w.alpha2 or 0:.5f},/",
            f"RatioAlpha21,{w.ratio if w.ratio is not None else 0.5:.5f},/",
            f"DataAngleRange,{ang(s.start)},{ang(s.stop)},/",
            f"ScanStepSize,{ang(s.step)},/",
            "ScanType,CONTINUOUS,/",
            f"ScanStepTime,{s.step_time or 1.0:9.2f},/",
            "RawScan",
        ]
        warn_if_rounded(s.y, "UDF")
        ints = [str(int(round(v))) for v in s.y]
        rows = [", ".join(ints[i:i + 8]) for i in range(0, len(ints), 8)]
        rows = [r + "," for r in rows[:-1]] + [rows[-1] + "/"]
        return ("\r\n".join(lines + rows) + "\r\n").encode("latin-1", errors="replace")


registry.register(PhilipsUDFFormat)
