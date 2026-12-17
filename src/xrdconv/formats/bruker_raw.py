"""Bruker / Siemens DIFFRAC binary ``.raw`` files.

Reads versions 1 (``RAW ``, DIFFRAC-AT), 2 (``RAW2``), 3 (``RAW1.01``,
DIFFRAC plus) and 4 (``RAW4.00``, DIFFRAC.SUITE). Writes version 3, the
layout most programs (EVA, TOPAS, HighScore, GSAS-II) read.

All values are little-endian. Intensities are float32 counts.
"""

from __future__ import annotations

import datetime as _dt
import struct
from typing import List

import numpy as np

from .._util import BinReader, BinWriter, check_equidistant
from ..base import FormatError, FormatHandler, registry
from ..model import COUNTS, Pattern, Scan, Wavelength, normalize_anode

V3_FILE_HEADER = 712
V3_RANGE_HEADER = 304


class BrukerRawFormat(FormatHandler):
    name = "bruker_raw"
    description = "Bruker/Siemens DIFFRAC RAW (binary, v1 to v4; writes v3)"
    extensions = (".raw",)
    binary = True
    multi_scan = True

    def sniff(self, head: bytes, filename: str = "") -> float:
        if head.startswith((b"RAW1.01", b"RAW4.00", b"RAW2")):
            return 1.0
        if head.startswith(b"RAW "):
            return 0.95
        return 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        if data.startswith(b"RAW1.01"):
            p = self._read_v3(data)
            p.metadata["raw_version"] = 3
        elif data.startswith(b"RAW4.00"):
            p = self._read_v4(data)
            p.metadata["raw_version"] = 4
        elif data.startswith(b"RAW2"):
            p = self._read_v2(data)
            p.metadata["raw_version"] = 2
        elif data.startswith(b"RAW "):
            p = self._read_v1(data)
            p.metadata["raw_version"] = 1
        else:
            raise FormatError("not a Bruker RAW file (unknown magic)")
        return p

    # -- version 1 ---------------------------------------------------------
    def _read_v1(self, data: bytes) -> Pattern:
        r = BinReader(data)
        p = Pattern()
        off = 4
        while True:
            n = r.u32(off)
            step_time = r.f32(off + 4)
            step = r.f32(off + 8)
            start = r.f32(off + 20)
            sample = r.str(off + 36, 32)
            a1 = r.f32(off + 68)
            a2 = r.f32(off + 72)
            following = r.u32(off + 148)
            y = r.f32_array(off + 152, n)
            meta = {"scan_mode": r.u32(off + 12)}
            for key, rel in (("theta_start", 24), ("chi_start", 28), ("phi_start", 32)):
                v = r.f32(off + rel)
                if v != -1e6:
                    meta[key] = v
            p.scans.append(Scan.from_step(start, step, y, step_time=step_time or None,
                                          y_unit=COUNTS, metadata=meta))
            if sample and not p.sample:
                p.sample = sample
            if a1 > 0 and p.wavelength.alpha1 is None:
                p.wavelength = Wavelength(alpha1=a1, alpha2=a2 if a2 > 0 else None).filled()
            off += 152 + 4 * n
            if following == 0 or off >= len(data):
                break
        return p

    # -- version 2 ---------------------------------------------------------
    def _read_v2(self, data: bytes) -> Pattern:
        r = BinReader(data)
        nranges = r.u16(4)
        p = Pattern(date=r.str(168, 20))
        anode = normalize_anode(r.str(188, 2))
        a1, a2, ratio = r.f32(190), r.f32(194), r.f32(198)
        p.wavelength = Wavelength(anode=anode, alpha1=a1 or None, alpha2=a2 or None,
                                  ratio=ratio or None).filled()
        off = 256
        for _ in range(nranges):
            hlen = r.u16(off)
            n = r.u16(off + 2)
            step_time = r.f32(off + 8)
            step = r.f32(off + 12)
            start = r.f32(off + 16)
            if hlen < 48:
                raise FormatError("RAW2 range header too short")
            y = r.f32_array(off + hlen, n)
            p.scans.append(Scan.from_step(start, step, y, step_time=step_time or None,
                                          y_unit=COUNTS))
            off += hlen + 4 * n
        return p

    # -- version 3 ---------------------------------------------------------
    def _read_v3(self, data: bytes) -> Pattern:
        r = BinReader(data)
        nranges = r.u32(12)
        p = Pattern(
            date=f"{r.str(16, 10)} {r.str(26, 10)}".strip(),
            sample=r.str(326, 60),
            comment=r.str(386, 160),
        )
        p.metadata.update(
            user=r.str(36, 72), site=r.str(108, 218), file_status=r.u32(8),
            goniometer_radius=r.f32(564),
        )
        anode = normalize_anode(r.str(608, 4))
        a1, a2, b, ratio = r.f64(624), r.f64(632), r.f64(640), r.f64(648)
        p.wavelength = Wavelength(
            anode=anode, alpha1=a1 or None, alpha2=a2 or None, beta=b or None,
            ratio=ratio if a2 else None,
        )
        off = V3_FILE_HEADER
        for _ in range(nranges):
            if off + 8 > len(data):
                break
            hlen = r.u32(off)
            n = r.u32(off + 4)
            if n == 0:
                break
            supp = r.u32(off + 256)
            start2t = r.f64(off + 16)
            step = r.f64(off + 176)
            step_time = r.f32(off + 192)
            meta = {
                "start_theta": r.f64(off + 8),
                "generator_kv": r.u32(off + 224),
                "generator_ma": r.u32(off + 228),
                "used_lambda": r.f64(off + 240),
                "rotation_rpm": r.f32(off + 208),
            }
            temp = r.f32(off + 212)
            if temp > 0:
                meta["temperature_K"] = temp
            # +248: varying-parameter bits (bit 0: a float64 measured 2-theta
            # follows each intensity); +252: bytes per data record
            varying = r.u32(off + 248)
            rec_size = r.u32(off + 252) or (12 if varying & 1 else 4)
            if rec_size < 4 or (varying & 1 and rec_size < 12):
                raise FormatError(f"RAW1.01 record size {rec_size} is not supported")
            dstart = off + hlen + supp
            if dstart + rec_size * n > len(data):
                raise FormatError("file truncated in the intensity data")
            if varying & 1:
                rec = np.dtype({"names": ["y", "x"], "formats": ["<f4", "<f8"],
                                "offsets": [0, 4], "itemsize": rec_size})
                arr = np.frombuffer(data, dtype=rec, count=n, offset=dstart)
                scan = Scan(x=arr["x"].astype(float), y=arr["y"].astype(float),
                            step_time=step_time or None, y_unit=COUNTS, metadata=meta)
            else:
                rec = np.dtype({"names": ["y"], "formats": ["<f4"], "itemsize": rec_size})
                y = np.frombuffer(data, dtype=rec, count=n, offset=dstart)["y"].astype(float)
                scan = Scan.from_step(start2t, step, y, step_time=step_time or None,
                                      y_unit=COUNTS, metadata=meta)
            p.scans.append(scan)
            off += hlen + supp + rec_size * n
        return p

    # -- version 4 ---------------------------------------------------------
    def _read_v4(self, data: bytes) -> Pattern:
        r = BinReader(data)
        p = Pattern(date=f"{r.str(12, 12)} {r.str(24, 10)}".strip())
        off = 61
        size = len(data)
        # file-level segments up to the first range (tag 0 or 160)
        while off + 8 <= size:
            tag, seglen = r.u32(off), r.u32(off + 4)
            if tag in (0, 160):
                break
            seglen = max(seglen, 8)
            if tag == 10 and seglen > 36:
                key = r.str(off + 12, 24)
                val = r.str(off + 36, seglen - 36)
                p.metadata[key] = val
                lk = key.lower()
                if "sampleid" in lk.replace(" ", "") or lk in ("sample", "sample name", "sampleid"):
                    p.sample = p.sample or val
            elif tag == 30 and seglen >= 120:
                b = off + 8 + 64
                avg, a1, a2, kb, ratio = (r.f64(b + 8 * i) for i in range(5))
                anode = normalize_anode(r.str(b + 44, 4))
                p.wavelength = Wavelength(anode=anode, alpha1=a1 or None,
                                          alpha2=a2 or None, beta=kb or None,
                                          ratio=ratio if a2 else None)
            off += seglen
        # ranges
        while off + 160 <= size:
            tag = r.u32(off)
            if tag not in (0, 160):
                break
            scan_type = r.str(off + 32, 24)
            start = r.f64(off + 72)
            step = r.f64(off + 80)
            n = r.u32(off + 88)
            step_time = r.f32(off + 92)
            datum = r.u32(off + 136) or 4
            hdr = r.u32(off + 140)
            meta = {
                "scan_type": scan_type,
                "generator_kv": r.f32(off + 100),
                "generator_ma": r.f32(off + 104),
                "used_lambda": r.f64(off + 112),
            }
            # axis start positions in the range sub-header
            sub, end = off + 160, off + 160 + hdr
            while sub + 8 <= end:
                stag, slen = r.u32(sub), max(r.u32(sub + 4), 8)
                if stag == 50 and slen >= 64:
                    axis = r.str(sub + 12, 24)
                    if axis:
                        meta[f"start_{axis}"] = r.f64(sub + 56)
                sub += slen
            if hdr >= 16:
                temp = r.f32(end - 16)
                if 7 < temp < 5000:
                    meta["temperature_K"] = temp
            if datum < 4:
                raise FormatError(f"RAW4 range with {datum}-byte data points is not supported")
            if end + datum * n > size:
                raise FormatError("file truncated in the intensity data")
            # each record starts with the float32 intensity; wider records
            # carry extra fields (flags) after it
            rec = np.dtype({"names": ["y"], "formats": ["<f4"], "itemsize": datum})
            y = np.frombuffer(data, dtype=rec, count=n, offset=end)["y"].astype(float)
            meta["datum_size"] = datum
            p.scans.append(Scan.from_step(start, step, y, step_time=step_time or None,
                                          y_unit=COUNTS, metadata=meta))
            off = end + datum * n
        if not p.scans:
            raise FormatError("RAW4 file holds no readable range")
        return p

    # -- writer (version 3) -------------------------------------------------
    def dumps(self, pattern: Pattern, **_) -> bytes:
        if not pattern.scans:
            raise FormatError("nothing to write")
        w = pattern.wavelength.filled()
        fh = BinWriter(V3_FILE_HEADER)
        fh.str(0, 8, "RAW1.01")
        fh.u32(8, 1)  # status: done
        fh.u32(12, len(pattern.scans))
        now = _dt.datetime.now()
        fh.str(16, 10, now.strftime("%m/%d/%y"))
        fh.str(26, 10, now.strftime("%H:%M:%S"))
        fh.str(36, 72, str(pattern.metadata.get("user", "")))
        fh.str(108, 218, str(pattern.metadata.get("site", "")))
        fh.str(326, 60, pattern.sample)
        fh.str(386, 160, pattern.comment)
        fh.f32(564, float(pattern.metadata.get("goniometer_radius", 0) or 0))
        fh.str(608, 4, w.anode or "")
        fh.f64(616, w.average or 0.0)
        fh.f64(624, w.alpha1 or 0.0)
        fh.f64(632, w.alpha2 or 0.0)
        fh.f64(640, w.beta or 0.0)
        fh.f64(648, w.ratio or 0.0)
        fh.str(656, 4, "A")
        total_time = 0.0
        parts: List[bytes] = []
        for s in pattern.scans:
            check_equidistant(s, "Bruker RAW")
            sc = s.as_counts()
            st = sc.step_time or 1.0
            total_time += st * len(sc)
            rh = BinWriter(V3_RANGE_HEADER)
            rh.u32(0, V3_RANGE_HEADER)
            rh.u32(4, len(sc))
            rh.f64(8, float(s.metadata.get("start_theta", sc.start / 2.0)))
            rh.f64(16, sc.start)
            for rel in (24, 32, 40, 48, 56):  # chi, phi, x, y, z drives: unused
                rh.f64(rel, -1e6 if rel in (24, 32) else 0.0)
            rh.f32(100, float(s.metadata.get("high_voltage", 0) or 0))
            rh.f64(176, sc.step)
            rh.f32(192, st)
            rh.u32(224, int(s.metadata.get("generator_kv", 0) or 0))
            rh.u32(228, int(s.metadata.get("generator_ma", 0) or 0))
            rh.f64(240, float(s.metadata.get("used_lambda", 0) or w.alpha1 or 0))
            rh.u32(248, 0)  # no varying parameters
            rh.u32(252, 4)  # bytes per data record
            rh.u32(256, 0)  # no supplementary headers
            parts.append(rh.bytes())
            parts.append(np.asarray(sc.y, dtype="<f4").tobytes())
        fh.f32(664, total_time)
        return fh.bytes() + b"".join(parts)


registry.register(BrukerRawFormat)
