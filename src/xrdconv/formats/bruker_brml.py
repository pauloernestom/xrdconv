"""Bruker DIFFRAC.SUITE ``.brml`` (a ZIP archive of XML files).

The measured data live in ``Experiment*/RawData*.xml``. Every
``<DataRoute>`` holds one scan: ``<Datum>`` rows of comma-separated values
whose columns are described by ``<DataViews>`` (``LogicName`` such as
``TwoTheta`` or ``MeasuredTime``). When those descriptions are missing the
usual column order *time, flag, 2-theta, theta, counts* is assumed.

The writer produces a minimal archive with the same structure; xrdconv and
other BRML readers open it, but DIFFRAC.EVA may ask for elements it lacks.
"""

from __future__ import annotations

import datetime as _dt
import io
import re
import zipfile
import xml.etree.ElementTree as ET
from typing import Dict, Optional

import numpy as np

from .. import _xml as X
from ..base import FormatError, FormatHandler, registry
from ..model import COUNTS, Pattern, Scan, Wavelength, normalize_anode

_X_NAMES = ("TwoTheta", "2Theta", "TwoThetaTheta", "Gonio")
_Y_HINTS = ("counter", "count", "intensity", "detector")


def _column_map(route: ET.Element):
    """Map column names to Datum positions from ``<DataViews>``.

    Returns ``(names, claimed, recorded)``: ``names`` maps a field name
    (``TwoTheta``, ``MeasuredTime``...) to its column, ``claimed`` is every
    column a view describes, ``recorded`` the columns of unnamed recorded
    (detector) views.
    """
    names: Dict[str, int] = {}
    claimed = set()
    recorded = []
    views = X.child(route, "DataViews")
    if views is None:
        return names, claimed, recorded
    for view in views:
        start = view.get("Start")
        if start is None:
            continue
        start = int(start)
        length = int(view.get("Length") or 1)
        claimed.update(range(start, start + length))
        fields = list(X.iter_local(view, "FieldDefinitions"))
        if fields:
            for i, fd in enumerate(fields[:length]):
                name = fd.get("AxisId") or fd.get("FieldName")
                if name:
                    names.setdefault(name, start + i)
            continue
        name = view.get("LogicName")
        if not name:
            for e in view.iter():
                name = e.get("LogicName") or e.get("VirtualAxisName") or e.get("AxisName")
                if name:
                    break
        if name:
            names.setdefault(name, start)
        elif "recorded" in (view.get("{http://www.w3.org/2001/XMLSchema-instance}type") or "").lower():
            recorded.append(start)
    return names, claimed, recorded


def _scan_axis(route: ET.Element, name: str):
    for info in X.iter_local(route, "ScanAxisInfo"):
        if info.get("AxisId") == name or info.get("AxisName") == name:
            return (X.float_of(X.child(info, "Start")),
                    X.float_of(X.child(info, "Stop")),
                    X.float_of(X.child(info, "Increment")))
    return None


def _value_attr(root: ET.Element, name: str) -> Optional[float]:
    el = X.find_local(root, name)
    if el is None:
        return None
    v = el.get("Value")
    try:
        return float(v) if v is not None else X.float_of(el)
    except ValueError:
        return None


class BrukerBrmlFormat(FormatHandler):
    name = "bruker_brml"
    description = "Bruker DIFFRAC.SUITE BRML (ZIP of XML)"
    extensions = (".brml",)
    binary = True
    multi_scan = True

    def sniff(self, head: bytes, filename: str = "") -> float:
        if not head.startswith(b"PK\x03\x04"):
            return 0.0
        if b"Experiment" in head[:2048] or b"DataContainer" in head[:2048]:
            return 0.95
        return 0.2 if filename.lower().endswith(".brml") else 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        try:
            zf = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile as e:
            raise FormatError("BRML is not a valid ZIP archive") from e
        names = sorted(
            (n for n in zf.namelist() if re.search(r"RawData\d*\.xml$", n, re.I)),
            key=lambda n: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", n)],
        )
        if not names:
            raise FormatError("BRML archive has no RawData*.xml")
        p = Pattern()
        for name in names:
            root = X.parse(zf.read(name))
            if p.wavelength.alpha1 is None:
                a1 = _value_attr(root, "WaveLengthAlpha1")
                if a1:
                    tube = X.find_local(root, "TubeMaterial")
                    anode = normalize_anode(tube.get("Value") if tube is not None and tube.get("Value") else X.text_of(tube))
                    p.wavelength = Wavelength(
                        anode=anode, alpha1=a1,
                        alpha2=_value_attr(root, "WaveLengthAlpha2"),
                        beta=_value_attr(root, "WaveLengthBeta"),
                        ratio=_value_attr(root, "WaveLengthRatio"),
                    )
            if not p.date:
                p.date = X.text_of(X.find_local(root, "TimeStampStarted"))
            if not p.sample:
                for tag in ("SampleName", "Name"):
                    el = X.find_local(root, tag)
                    if el is not None and (el.get("Value") or X.text_of(el)):
                        p.sample = el.get("Value") or X.text_of(el)
                        break
            for route in X.iter_local(root, "DataRoute"):
                scan = self._read_route(route)
                if scan is not None:
                    scan.metadata["source_file"] = name
                    p.scans.append(scan)
        if not p.sample:
            p.sample = self._sample_from_container(zf)
        if not p.scans:
            raise FormatError("BRML archive holds no measured data")
        return p

    @staticmethod
    def _sample_from_container(zf: zipfile.ZipFile) -> str:
        for n in zf.namelist():
            if n.lower().endswith("datacontainer.xml"):
                try:
                    root = X.parse(zf.read(n))
                except ET.ParseError:
                    return ""
                el = X.find_local(root, "SampleName")
                return X.text_of(el) if el is not None else ""
        return ""

    def _read_route(self, route: ET.Element) -> Optional[Scan]:
        rows = []
        for d in X.children(route, "Datum"):
            t = X.text_of(d)
            if t:
                rows.append([float(v) for v in t.split(",") if v.strip()])
        if not rows:
            return None
        width = min(len(r) for r in rows)
        arr = np.array([r[:width] for r in rows])
        cols, claimed, recorded = _column_map(route)
        info = X.child(route, "ScanInformation")
        step_time = X.float_of(X.find_local(info, "TimePerStep")) if info is not None else None

        xi = next((cols[n] for n in _X_NAMES if n in cols and cols[n] < width), None)
        yi = next((i for n, i in cols.items()
                   if any(h in n.lower() for h in _Y_HINTS) and i < width), None)
        if yi is None:
            yi = next((i for i in recorded if i < width), None)
        if yi is None and claimed:
            free = [i for i in range(width) if i not in claimed]
            yi = free[-1] if free else None
        ti = cols.get("MeasuredTime")
        if yi is None:
            yi = width - 1
        if xi is None and not cols and width >= 4:
            xi = 2
        if ti is None and not cols and width >= 4:
            ti = 0
        y = arr[:, yi]
        if xi is not None and xi != yi:
            x = arr[:, xi]
        else:
            ax = _scan_axis(route, "TwoTheta") or _scan_axis(route, "2Theta")
            if not ax or ax[0] is None or ax[2] is None:
                raise FormatError("BRML route without 2-theta positions")
            x = ax[0] + ax[2] * np.arange(y.size)
        if ti is not None and ti not in (xi, yi):
            t = arr[:, ti]
            if np.all(t > 0):
                step_time = step_time or float(np.mean(t))
        meta = {}
        if info is not None:
            meta["scan_mode"] = X.text_of(X.child(info, "ScanMode"))
        return Scan(x=x, y=y, step_time=step_time, y_unit=COUNTS, metadata=meta)

    def dumps(self, pattern: Pattern, **_) -> bytes:
        w = pattern.wavelength.filled()
        stamp = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
        root = ET.Element("RawData", {"AppVersion": "xrdconv"})
        ET.SubElement(root, "TimeStampStarted").text = stamp
        sample = ET.SubElement(root, "SampleName")
        sample.text = pattern.sample
        fixed = ET.SubElement(root, "FixedInformation")
        inst = ET.SubElement(fixed, "Instrument")
        tube = ET.SubElement(inst, "Tube")
        ET.SubElement(tube, "TubeMaterial", {"Value": w.anode or ""})
        for tag, v in (("WaveLengthAlpha1", w.alpha1), ("WaveLengthAlpha2", w.alpha2),
                       ("WaveLengthBeta", w.beta), ("WaveLengthRatio", w.ratio)):
            if v is not None:
                ET.SubElement(tube, tag, {"Value": f"{v:.7g}", "Unit": "Angstrom"})
        routes = ET.SubElement(root, "DataRoutes")
        for s in pattern.scans:
            sc = s.as_counts()
            st = sc.step_time or 1.0
            route = ET.SubElement(routes, "DataRoute", {"RouteFlag": "Final"})
            info = ET.SubElement(route, "ScanInformation")
            ET.SubElement(info, "ScanMode").text = "StepScan"
            ET.SubElement(info, "TimePerStep").text = f"{st:g}"
            axes = ET.SubElement(info, "ScanAxes")
            ax = ET.SubElement(axes, "ScanAxisInfo", {"AxisId": "TwoTheta", "AxisName": "TwoTheta"})
            ET.SubElement(ax, "Unit", {"Base": "Degree"})
            ET.SubElement(ax, "Start").text = f"{sc.start:.6f}"
            ET.SubElement(ax, "Stop").text = f"{sc.stop:.6f}"
            ET.SubElement(ax, "Increment").text = f"{sc.step:.6f}"
            ET.SubElement(info, "MeasurementPoints").text = str(len(sc))
            views = ET.SubElement(route, "DataViews")
            for i, name in enumerate(("MeasuredTime", "Flag", "TwoTheta", "Theta", "Counter1D")):
                v = ET.SubElement(views, "RawDataView", {"Start": str(i), "Length": "1"})
                ET.SubElement(v, "Recording", {"LogicName": name})
            for xv, yv in zip(sc.x, sc.y):
                ET.SubElement(route, "Datum").text = (
                    f"{st:g},1,{xv:.6f},{xv / 2:.6f},{yv:.6g}")
        container = ET.Element("DataContainer")
        ET.SubElement(container, "SampleName").text = pattern.sample
        ET.SubElement(container, "RawDataReferenceList").text = "Experiment0/RawData0.xml"
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("DataContainer.xml", X.to_bytes(container))
            zf.writestr("Experiment0/RawData0.xml", X.to_bytes(root))
        return buf.getvalue()


registry.register(BrukerBrmlFormat)
