"""PANalytical / Malvern Panalytical ``.xrdml`` (XML).

Reads every schema version (1.0 to 2.x) by matching element names without
their namespace. Writes schema 1.5, which HighScore and most third-party
programs accept.
"""

from __future__ import annotations

import datetime as _dt
import xml.etree.ElementTree as ET

import numpy as np

from .. import _xml as X
from .._util import text_head
from ..base import FormatError, FormatHandler, registry
from ..model import COUNTS, CPS, Pattern, Scan, Wavelength, normalize_anode

NS15 = "http://www.xrdml.com/XRDMeasurement/1.5"

_SCAN_AXES = ("2Theta", "Gonio", "2Theta-Omega", "Omega-2Theta")


def local_name(el: ET.Element) -> str:
    return X.local(el.tag)


def _axis_positions(dp: ET.Element, n: int):
    """Return {axis: array} for every <positions> element."""
    out = {}
    for pos in X.children(dp, "positions"):
        axis = pos.get("axis", "")
        lst = X.child(pos, "listPositions")
        if lst is not None and X.text_of(lst):
            vals = np.array(X.text_of(lst).split(), dtype=float)
        else:
            start = X.float_of(X.child(pos, "startPosition"))
            end = X.float_of(X.child(pos, "endPosition"))
            common = X.float_of(X.child(pos, "commonPosition"))
            if start is not None and end is not None:
                vals = np.linspace(start, end, n) if n > 1 else np.array([start])
            elif common is not None:
                vals = np.full(n, common)
            else:
                continue
        out[axis] = vals
    return out


class XRDMLFormat(FormatHandler):
    name = "xrdml"
    description = "PANalytical XRDML (XML)"
    extensions = (".xrdml",)
    multi_scan = True

    def sniff(self, head: bytes, filename: str = "") -> float:
        t = text_head(head[:4096])
        if "xrdMeasurements" in t or "xrdml.com" in t:
            return 1.0
        return 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        try:
            root = X.parse(data)
        except ET.ParseError as e:
            raise FormatError(f"invalid XRDML: {e}") from e
        p = Pattern()
        sample = X.find_local(root, "sample")
        if sample is not None:
            p.sample = X.text_of(X.child(sample, "name")) or X.text_of(X.child(sample, "id"))
            p.metadata["sample_id"] = X.text_of(X.child(sample, "id"))
        com = X.find_local(root, "comment")
        if com is not None:
            p.comment = "\n".join(X.text_of(e) for e in X.children(com, "entry"))

        wl = X.find_local(root, "usedWavelength")
        anode = normalize_anode(X.text_of(X.find_local(root, "anodeMaterial"))) or None
        if wl is not None:
            p.wavelength = Wavelength(
                anode=anode,
                alpha1=X.float_of(X.child(wl, "kAlpha1")),
                alpha2=X.float_of(X.child(wl, "kAlpha2")),
                beta=X.float_of(X.child(wl, "kBeta")),
                ratio=X.float_of(X.child(wl, "ratioKAlpha2KAlpha1")),
            )
        elif anode:
            p.wavelength = Wavelength.from_anode(anode)
        tube = X.find_local(root, "xRayTube")
        if tube is not None:
            p.metadata["tension_kV"] = X.float_of(X.child(tube, "tension"))
            p.metadata["current_mA"] = X.float_of(X.child(tube, "current"))

        for scan_el in X.iter_local(root, "scan"):
            dp = X.child(scan_el, "dataPoints")
            if dp is None:
                continue
            ints_el = X.child(dp, "intensities")
            if ints_el is None:
                ints_el = X.child(dp, "counts")
            if ints_el is None or not X.text_of(ints_el):
                continue
            y = np.array(X.text_of(ints_el).split(), dtype=float)
            n = y.size
            # Schema 1.x <intensities> already include the attenuator; 2.x <counts>
            # are raw and must be multiplied by the factors.
            if local_name(ints_el) == "counts":
                att = X.child(dp, "beamAttenuationFactors")
                common = X.float_of(X.child(dp, "commonBeamAttenuationFactor"))
                if att is not None and X.text_of(att):
                    f = np.array(X.text_of(att).split(), dtype=float)
                    if f.size == n:
                        y = y * f
                elif common:
                    y = y * common
            axes = _axis_positions(dp, n)
            axis_name = next((a for a in _SCAN_AXES if a in axes), None)
            if axis_name is None:
                scan_axis = scan_el.get("scanAxis", "")
                varying = [a for a, v in axes.items() if v.size and np.ptp(v) > 0]
                axis_name = scan_axis if scan_axis in axes else (varying[0] if varying else None)
            if axis_name is None:
                raise FormatError("XRDML scan without a usable position axis")
            x = axes[axis_name]
            unit = (ints_el.get("unit") or "counts").lower()
            ct_el = X.child(dp, "commonCountingTime")
            step_time = X.float_of(ct_el)
            if step_time is None:
                ctl = X.child(dp, "countingTimes")
                if ctl is not None and X.text_of(ctl):
                    step_time = float(np.mean(np.array(X.text_of(ctl).split(), dtype=float)))
            meta = {"mode": scan_el.get("mode"), "scan_axis": scan_el.get("scanAxis")}
            for a, v in axes.items():
                if a != axis_name and v.size:
                    meta[f"start_{a}"] = float(v[0])
            stamp = X.find_local(scan_el, "startTimeStamp")
            if stamp is not None and not p.date:
                p.date = X.text_of(stamp)
            p.scans.append(Scan(
                x=x, y=y, step_time=step_time,
                x_label="2Theta" if axis_name in ("2Theta", "Gonio") else axis_name,
                y_unit=CPS if unit == "cps" else COUNTS, metadata=meta,
            ))
        if not p.scans:
            raise FormatError("XRDML file holds no scan data")
        return p

    def dumps(self, pattern: Pattern, **_) -> bytes:
        ET.register_namespace("", NS15)
        q = lambda t: f"{{{NS15}}}{t}"  # noqa: E731
        sub = ET.SubElement
        root = ET.Element(q("xrdMeasurements"), {"status": "Completed"})
        root.set("{http://www.w3.org/2001/XMLSchema-instance}schemaLocation",
                 f"{NS15} http://www.xrdml.com/XRDMeasurement/1.5/XRDMeasurement.xsd")
        if pattern.comment:
            c = sub(root, q("comment"))
            for line in pattern.comment.splitlines():
                sub(c, q("entry")).text = line
        smp = sub(root, q("sample"), {"type": "To be analyzed"})
        sub(smp, q("id")).text = pattern.metadata.get("sample_id") or pattern.sample
        sub(smp, q("name")).text = pattern.sample
        meas = sub(root, q("xrdMeasurement"), {"measurementType": "Scan", "status": "Completed"})
        w = pattern.wavelength.filled()
        uw = sub(meas, q("usedWavelength"), {"intended": "K-Alpha 1"})
        for tag, v in (("kAlpha1", w.alpha1), ("kAlpha2", w.alpha2), ("kBeta", w.beta)):
            sub(uw, q(tag), {"unit": "Angstrom"}).text = f"{(v or 0):.7f}"
        sub(uw, q("ratioKAlpha2KAlpha1")).text = f"{(w.ratio if w.ratio is not None else 0.5):.4f}"
        ibp = sub(meas, q("incidentBeamPath"))
        tube = sub(ibp, q("xRayTube"), {"name": "unknown"})
        sub(tube, q("tension"), {"unit": "kV"}).text = str(pattern.metadata.get("tension_kV") or 0)
        sub(tube, q("current"), {"unit": "mA"}).text = str(pattern.metadata.get("current_mA") or 0)
        sub(tube, q("anodeMaterial")).text = w.anode or ""
        stamp = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
        for i, s in enumerate(pattern.scans):
            sc = s.as_counts()
            scan = sub(meas, q("scan"), {"appendNumber": str(i), "mode": "Continuous",
                                         "scanAxis": "Gonio", "status": "Completed"})
            hdr = sub(scan, q("header"))
            sub(hdr, q("startTimeStamp")).text = stamp
            sub(hdr, q("endTimeStamp")).text = stamp
            auth = sub(hdr, q("author"))
            sub(auth, q("name")).text = "xrdconv"
            src = sub(hdr, q("source"))
            sub(src, q("applicationSoftware"), {"version": _version()}).text = "xrdconv"
            dp = sub(scan, q("dataPoints"))
            if sc.is_equidistant():
                pos = sub(dp, q("positions"), {"axis": "2Theta", "unit": "deg"})
                sub(pos, q("startPosition")).text = f"{sc.start:.6f}"
                sub(pos, q("endPosition")).text = f"{sc.stop:.6f}"
                om = sub(dp, q("positions"), {"axis": "Omega", "unit": "deg"})
                sub(om, q("startPosition")).text = f"{sc.start / 2:.6f}"
                sub(om, q("endPosition")).text = f"{sc.stop / 2:.6f}"
            else:
                pos = sub(dp, q("positions"), {"axis": "2Theta", "unit": "deg"})
                sub(pos, q("listPositions")).text = " ".join(f"{v:.6f}" for v in sc.x)
                om = sub(dp, q("positions"), {"axis": "Omega", "unit": "deg"})
                sub(om, q("listPositions")).text = " ".join(f"{v / 2:.6f}" for v in sc.x)
            sub(dp, q("commonCountingTime"), {"unit": "seconds"}).text = f"{sc.step_time or 1.0:g}"
            unit = "counts" if sc.y_unit == COUNTS else "cps"
            sub(dp, q("intensities"), {"unit": unit}).text = " ".join(
                f"{v:.6g}" for v in sc.y)
        return X.to_bytes(root)


def _version() -> str:
    from .. import __version__
    return __version__


registry.register(XRDMLFormat)
