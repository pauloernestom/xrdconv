"""Philips PC-APD binary ``.rd`` (raw data) and ``.sd`` (processed data).

Layout (little-endian)::

    0     4  magic "V3RD" or "V5RD" (SD files may use "V3SD"/"V5SD")
    84    1  diffractometer type index
    85    1  anode index (Cu, Mo, Fe, Cr, Other)
    86    1  focus type index (BF, NF, FF, LFF)
    138   8  file name
    146  20  sample identification
    214   8  step size (float64)
    222   8  start angle (float64)
    230   8  end angle (float64)
    250 / 810  data start for V3 / V5

Each intensity is a uint16 ``p`` with counts = p*p/100, so the largest count
that fits is 655.35**2 = 429 483.
"""

from __future__ import annotations

import warnings

import numpy as np

from .._util import warn_if_rounded, BinReader, BinWriter, check_equidistant
from ..base import FormatError, FormatHandler, registry
from ..model import COUNTS, Pattern, Scan, Wavelength

DIFFRACTOMETERS = ("PW1800", "PW1710 based system", "PW1840",
                   "PW3710 based system", "Undefined", "X'Pert MPD")
ANODES = ("Cu", "Mo", "Fe", "Cr", "Other")
FOCI = ("BF", "NF", "FF", "LFF")
MAX_COUNTS = 65535 ** 2 / 100.0


def encode_counts(counts: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(counts, dtype=float), 0, None)
    p = np.rint(np.sqrt(100.0 * c))
    if np.any(p > 65535):
        warnings.warn("Philips RD: counts above 429483 were clipped", stacklevel=3)
    return np.clip(p, 0, 65535).astype("<u2")


def decode_counts(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return p * p / 100.0


class PhilipsRDFormat(FormatHandler):
    name = "philips_rd"
    description = "Philips PC-APD RD (binary raw data)"
    extensions = (".rd",)
    binary = True
    kind = "RD"

    def sniff(self, head: bytes, filename: str = "") -> float:
        if head[:4] in (b"V3RD", b"V5RD"):
            return 1.0 if self.kind == "RD" else 0.5
        if head[:4] in (b"V3SD", b"V5SD"):
            return 1.0 if self.kind == "SD" else 0.5
        return 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        magic = data[:4]
        if magic[:1] != b"V" or magic[2:4] not in (b"RD", b"SD"):
            raise FormatError("not a Philips RD/SD file")
        version = magic[:2].decode()
        r = BinReader(data)
        dstart = 250 if version == "V3" else 810
        step, start, end = r.f64(214), r.f64(222), r.f64(230)
        if step <= 0:
            raise FormatError("Philips RD: invalid step size")
        n = int((end - start) / step + 1 + 1e-6)
        avail = (len(data) - dstart) // 2
        n = min(n, avail)
        raw = np.frombuffer(data, dtype="<u2", count=n, offset=dstart)
        anode_i = r.u8(85)
        anode = ANODES[anode_i] if anode_i < len(ANODES) else None
        p = Pattern(sample=r.str(146, 20))
        p.wavelength = Wavelength.from_anode(anode) if anode and anode != "Other" else Wavelength()
        dt = r.u8(84)
        foc = r.u8(86)
        p.metadata.update(
            version=version,
            kind=magic[2:4].decode(),
            diffractometer=DIFFRACTOMETERS[dt] if dt < len(DIFFRACTOMETERS) else dt,
            focus=FOCI[foc] if foc < len(FOCI) else foc,
            file_name=r.str(138, 8),
        )
        p.scans.append(Scan.from_step(start, step, decode_counts(raw), y_unit=COUNTS))
        return p

    def dumps(self, pattern: Pattern, scan: int = 0, **_) -> bytes:
        if len(pattern.scans) > 1 and scan == 0:
            warnings.warn("Philips RD holds one scan; writing the first", stacklevel=3)
        s = pattern.scans[scan].as_counts()
        check_equidistant(s, "Philips RD")
        w = BinWriter(250)
        w.str(0, 4, "V3" + self.kind)
        w.u8(84, 3)  # PW3710 based system
        anode = pattern.wavelength.filled().anode
        w.u8(85, ANODES.index(anode) if anode in ANODES else 4)
        w.u8(86, 3)  # LFF
        w.str(138, 8, "")
        w.str(146, 20, pattern.sample)
        w.f64(214, s.step)
        w.f64(222, s.start)
        w.f64(230, s.start + s.step * (len(s) - 1))
        warn_if_rounded(s.y, "Philips RD")
        return w.bytes() + encode_counts(s.y).tobytes()


class PhilipsSDFormat(PhilipsRDFormat):
    name = "philips_sd"
    description = "Philips PC-APD SD (binary processed data)"
    extensions = (".sd",)
    kind = "SD"
    # The SD magic varies between PC-APD releases, so SD is read-only:
    # write RD instead, which every program accepts.
    can_write = False


registry.register(PhilipsRDFormat)
registry.register(PhilipsSDFormat)
