"""Rigaku ``.ras`` (SmartLab / Ultima text) and ``.rasx`` (SmartLab Studio II ZIP).

RAS layout::

    *RAS_DATA_START
    *RAS_HEADER_START
    *MEAS_SCAN_START "5.0000"
    ...
    *RAS_HEADER_END
    *RAS_INT_START
    5.0000 123 1.0000          (angle, counts, attenuator factor)
    *RAS_INT_END
    *RAS_DATA_END

A file may hold several ``RAS_DATA`` blocks; each becomes one scan.

RASX is a ZIP archive with ``Data0/Profile0.txt`` (tab-separated angle,
counts, attenuator factor) and ``Data0/MesurementConditions0.xml`` (sic).
"""

from __future__ import annotations

import io
import re
import warnings
import zipfile
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional

import numpy as np

from .. import _xml as X
from .._util import ang, decode_text, one_line, text_head, try_float, unquote
from ..base import FormatError, FormatHandler, registry
from ..model import COUNTS, Pattern, Scan, Wavelength, normalize_anode


def _step_time(start, step, speed, unit: str) -> Optional[float]:
    """Seconds per step from a scan speed (deg/min) or a fixed time."""
    if not speed:
        return None
    unit = (unit or "").lower()
    if "sec" in unit or unit in ("s", "sec"):
        return speed  # step scan: time per step
    if step and speed > 0:
        return abs(step) / speed * 60.0  # continuous: deg/min
    return None


def _ascending(arr: np.ndarray) -> np.ndarray:
    """Reverse rows of a scan recorded from high to low angle."""
    if arr.shape[0] > 1 and arr[-1, 0] < arr[0, 0]:
        return arr[::-1].copy()
    return arr


def _intensity(arr: np.ndarray, apply: bool, meta: dict) -> np.ndarray:
    """Column 2 as stored, or multiplied by column 3 when ``apply`` is set.

    No Rigaku document says whether column 2 is already corrected for the
    attenuator, and other readers keep it as stored, so that is the default.
    The factors are kept in ``metadata["attenuation"]`` when they vary.
    """
    if arr.shape[1] >= 3 and not np.all(arr[:, 2] == 1):
        meta["attenuation"] = arr[:, 2].copy()
        if not apply:
            warnings.warn("Rigaku attenuator factors differ from 1 and were not applied; "
                          "pass apply_attenuation=True to multiply them in", stacklevel=4)
    return _apply_attenuation(arr) if apply else arr[:, 1].copy()


def _apply_attenuation(arr: np.ndarray) -> np.ndarray:
    y = arr[:, 1].copy()
    if arr.shape[1] >= 3:
        att = arr[:, 2]
        good = np.isfinite(att) & (att > 0)
        y[good] *= att[good]
    return y


class RigakuRasFormat(FormatHandler):
    name = "rigaku_ras"
    description = "Rigaku RAS (text)"
    extensions = (".ras",)
    multi_scan = True

    def sniff(self, head: bytes, filename: str = "") -> float:
        t = text_head(head[:256]).lstrip("﻿")
        return 1.0 if t.startswith("*RAS_DATA_START") or "*RAS_HEADER_START" in t else 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        att = options.get("apply_attenuation", False)
        text = decode_text(data)
        p = Pattern()
        header: Dict[str, str] = {}
        rows: List[List[float]] = []
        in_int = False
        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.startswith("*"):
                key, _, val = line[1:].partition(" ")
                if key == "RAS_DATA_START":
                    header, rows = {}, []
                elif key == "RAS_INT_START":
                    in_int = True
                elif key == "RAS_INT_END":
                    in_int = False
                    self._finish_block(p, header, rows, att)
                    rows = []
                elif key == "RAS_DATA_END":
                    self._finish_block(p, header, rows, att)
                    header, rows = {}, []
                elif not in_int:
                    header[key] = unquote(val)
                continue
            if in_int:
                vals = [float(v) for v in line.split()]
                if len(vals) >= 2:
                    rows.append(vals)
        if rows:  # file without RAS_INT_END
            self._finish_block(p, header, rows, att)
        if not p.scans:
            raise FormatError("RAS file holds no intensity data")
        return p

    def _finish_block(self, p: Pattern, h: Dict[str, str], rows: List[List[float]],
                      att: bool = True) -> None:
        if not rows:
            return
        width = min(len(r) for r in rows)
        arr = _ascending(np.array([r[:width] for r in rows]))
        bmeta: dict = {}
        y = _intensity(arr, att, bmeta)
        start = try_float(h.get("MEAS_SCAN_START"))
        step = try_float(h.get("MEAS_SCAN_STEP"))
        speed = try_float(h.get("MEAS_SCAN_SPEED"))
        st = _step_time(start, step, speed, h.get("MEAS_SCAN_SPEED_UNIT", ""))
        axis = h.get("MEAS_SCAN_AXIS_X", "TwoThetaTheta")
        p.scans.append(Scan(
            x=arr[:, 0], y=y, step_time=st, y_unit=COUNTS,
            x_label="2Theta" if "TwoTheta" in axis else axis,
            metadata={**{k: v for k, v in h.items() if k.startswith("MEAS_")}, **bmeta},
        ))
        if not p.sample:
            p.sample = h.get("FILE_SAMPLE", "") or h.get("FILE_MEMO", "")
        if not p.comment:
            p.comment = h.get("FILE_COMMENT", "")
        if p.wavelength.alpha1 is None:
            p.wavelength = Wavelength(
                anode=normalize_anode(h.get("HW_XG_TARGET_NAME")),
                alpha1=try_float(h.get("HW_XG_WAVE_LENGTH_ALPHA1")),
                alpha2=try_float(h.get("HW_XG_WAVE_LENGTH_ALPHA2")),
                beta=try_float(h.get("HW_XG_WAVE_LENGTH_BETA")),
            )
            if p.wavelength.alpha2:
                p.wavelength.ratio = 0.5
        if not p.date:
            p.date = h.get("MEAS_SCAN_START_TIME", "")
        for k in ("HW_XG_VOLTAGE", "HW_XG_CURRENT"):
            if k in h:
                p.metadata.setdefault(k, h[k])

    def dumps(self, pattern: Pattern, **_) -> bytes:
        w = pattern.wavelength.filled()
        out: List[str] = []
        for s in pattern.scans:
            sc = s.as_counts()
            st = sc.step_time or 1.0
            step = sc.step
            speed = abs(step) / st * 60.0 if step else 0.0
            hdr = {
                "FILE_COMMENT": pattern.comment.replace("\n", " "),
                "FILE_SAMPLE": one_line(pattern.sample),
                "FILE_TYPE": "RAS_RAW",
                "HW_XG_TARGET_NAME": w.anode or "",
                "HW_XG_WAVE_LENGTH_ALPHA1": f"{w.alpha1 or 0:.6f}",
                "HW_XG_WAVE_LENGTH_ALPHA2": f"{w.alpha2 or 0:.6f}",
                "HW_XG_WAVE_LENGTH_BETA": f"{w.beta or 0:.6f}",
                "HW_XG_WAVE_LENGTH_UNIT": "Angstrom",
                "MEAS_DATA_COUNT": str(len(sc)),
                "MEAS_SCAN_AXIS_X": "TwoThetaTheta",
                "MEAS_SCAN_MODE": "CONTINUOUS",
                "MEAS_SCAN_SPEED": f"{speed:.4f}",
                "MEAS_SCAN_SPEED_UNIT": "deg/min",
                "MEAS_SCAN_START": ang(sc.start),
                "MEAS_SCAN_STEP": ang(step),
                "MEAS_SCAN_STOP": ang(sc.stop),
                "MEAS_SCAN_UNIT_X": "deg",
                "MEAS_SCAN_UNIT_Y": "counts",
            }
            out.append("*RAS_DATA_START")
            out.append("*RAS_HEADER_START")
            out.extend(f'*{k} "{v}"' for k, v in hdr.items())
            out.append("*RAS_HEADER_END")
            out.append("*RAS_INT_START")
            out.extend(f"{ang(x)} {y:.6g} 1.0000" for x, y in zip(sc.x, sc.y))
            out.append("*RAS_INT_END")
            out.append("*RAS_DATA_END")
        return ("\r\n".join(out) + "\r\n").encode("utf-8")


class RigakuRasxFormat(FormatHandler):
    name = "rigaku_rasx"
    description = "Rigaku RASX (ZIP with Profile text and XML conditions)"
    extensions = (".rasx",)
    binary = True
    multi_scan = True

    def sniff(self, head: bytes, filename: str = "") -> float:
        if not head.startswith(b"PK\x03\x04"):
            return 0.0
        if b"Data0/" in head[:1024] or b"Root.xml" in head[:1024]:
            return 0.95
        return 0.2 if filename.lower().endswith(".rasx") else 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        try:
            zf = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile as e:
            raise FormatError("RASX is not a valid ZIP archive") from e
        profiles = sorted(n for n in zf.namelist() if re.search(r"Profile\d*\.txt$", n, re.I))
        if not profiles:
            raise FormatError("RASX archive has no Profile*.txt")
        p = Pattern()
        for prof in profiles:
            folder, _, fname = prof.rpartition("/")
            idx = re.search(r"(\d+)\.txt$", fname)
            num = idx.group(1) if idx else "0"
            cond = None
            for cand in (f"MesurementConditions{num}.xml", f"MeasurementConditions{num}.xml"):
                path = f"{folder}/{cand}" if folder else cand
                if path in zf.namelist():
                    cond = X.parse(zf.read(path))
                    break
            rows = []
            for line in decode_text(zf.read(prof)).splitlines():
                parts = line.replace(",", " ").split()
                try:
                    vals = [float(v) for v in parts]
                except ValueError:
                    continue
                if len(vals) >= 2:
                    rows.append(vals)
            if not rows:
                continue
            width = min(len(r) for r in rows)
            arr = _ascending(np.array([r[:width] for r in rows]))
            meta, st = {}, None
            if cond is not None:
                st = self._conditions(p, cond, meta)
            y = _intensity(arr, options.get("apply_attenuation", False), meta)
            p.scans.append(Scan(x=arr[:, 0], y=y, step_time=st,
                                y_unit=COUNTS, metadata=meta))
        if not p.scans:
            raise FormatError("RASX archive holds no profile data")
        return p

    @staticmethod
    def _conditions(p: Pattern, root: ET.Element, meta: dict) -> Optional[float]:
        def val(name):
            return X.text_of(X.find_local(root, name))

        if not p.sample:
            p.sample = val("SampleName")
        if not p.comment:
            p.comment = val("Comment") or val("Memo")
        if p.wavelength.alpha1 is None:
            p.wavelength = Wavelength(
                anode=normalize_anode(val("TargetName")) or None,
                alpha1=try_float(val("WavelengthKalpha1")),
                alpha2=try_float(val("WavelengthKalpha2")),
                beta=try_float(val("WavelengthKbeta")),
            )
            if p.wavelength.alpha2:
                p.wavelength.ratio = 0.5
        scan = X.find_local(root, "ScanInformation")
        if scan is None:
            return None
        get = lambda n: X.text_of(X.child(scan, n))  # noqa: E731
        for k in ("AxisName", "Mode", "Start", "Stop", "Step", "Speed", "SpeedUnit", "Unit"):
            if get(k):
                meta[k] = get(k)
        return _step_time(try_float(get("Start")), try_float(get("Step")),
                          try_float(get("Speed")), get("SpeedUnit") or "deg/min")

    def dumps(self, pattern: Pattern, **_) -> bytes:
        w = pattern.wavelength.filled()
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            root = ET.Element("Root")
            for i, s in enumerate(pattern.scans):
                sc = s.as_counts()
                st = sc.step_time or 1.0
                ET.SubElement(root, "Data", {"Path": f"Data{i}"})
                prof = "\r\n".join(f"{ang(x)}\t{y:.6g}\t1" for x, y in zip(sc.x, sc.y)) + "\r\n"
                zf.writestr(f"Data{i}/Profile0.txt", prof.encode("utf-8"))
                mc = ET.Element("MeasurementConditions")
                gi = ET.SubElement(mc, "GeneralInformation")
                ET.SubElement(gi, "SampleName").text = pattern.sample
                ET.SubElement(gi, "Comment").text = pattern.comment
                hw = ET.SubElement(mc, "HWConfigurations")
                xg = ET.SubElement(hw, "XrayGenerator")
                ET.SubElement(xg, "TargetName").text = w.anode or ""
                ET.SubElement(xg, "WavelengthKalpha1").text = f"{w.alpha1 or 0:.6f}"
                ET.SubElement(xg, "WavelengthKalpha2").text = f"{w.alpha2 or 0:.6f}"
                ET.SubElement(xg, "WavelengthKbeta").text = f"{w.beta or 0:.6f}"
                si = ET.SubElement(mc, "ScanInformation")
                step = sc.step
                for tag, v in (("AxisName", "TwoThetaTheta"), ("Mode", "Continuous"),
                               ("Start", f"{sc.start:.4f}"), ("Stop", f"{sc.stop:.4f}"),
                               ("Step", ang(step)),
                               ("Speed", f"{abs(step) / st * 60.0 if step else 0:.4f}"),
                               ("SpeedUnit", "deg/min"), ("Unit", "deg")):
                    ET.SubElement(si, tag).text = v
                zf.writestr(f"Data{i}/MesurementConditions0.xml", X.to_bytes(mc))
            zf.writestr("Root.xml", X.to_bytes(root))
        return buf.getvalue()


registry.register(RigakuRasFormat)
registry.register(RigakuRasxFormat)
