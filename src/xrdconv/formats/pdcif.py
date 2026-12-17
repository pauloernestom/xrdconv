"""Powder CIF (pdCIF) ``.cif``.

Reads the first loop that holds a 2-theta column (or a 2-theta range
definition) and an intensity column. Values with standard uncertainties in
parentheses, such as ``1234(35)``, are split into value and esd.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

import numpy as np

from .._util import ang, decode_text, one_line, text_head, try_float
from ..base import FormatError, FormatHandler, registry
from ..model import COUNTS, CPS, Pattern, Scan, Wavelength

X_TAGS = ("_pd_meas_2theta_scan", "_pd_proc_2theta_corrected", "_pd_meas_angle_2theta",
          "_pd_meas_2theta")
Y_TAGS = ("_pd_meas_counts_total", "_pd_meas_intensity_total", "_pd_proc_intensity_total",
          "_pd_proc_intensity_net", "_pd_calc_intensity_total")
_SU = re.compile(r"^([-+]?[\d.]+(?:[eE][-+]?\d+)?)\((\d+)\)$")


def _value_su(tok: str):
    m = _SU.match(tok)
    if not m:
        v = try_float(tok)
        return (np.nan if v is None else v), None
    val, su = m.group(1), m.group(2)
    dec = len(val.split(".")[1]) if "." in val and "e" not in val.lower() else 0
    return float(val), float(su) * 10 ** (-dec)


def tokenize(text: str) -> List[str]:
    """Split CIF text into tokens: quoted strings, ``;`` text fields, words.

    Comments are dropped. Text fields are returned with a leading ``\x00``
    so they never look like tags or keywords.
    """
    toks: List[str] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(";"):
            buf = [line[1:]]
            i += 1
            while i < len(lines) and not lines[i].startswith(";"):
                buf.append(lines[i])
                i += 1
            toks.append("\x00" + "\n".join(buf).strip())
            i += 1
            continue
        j, n = 0, len(line)
        while j < n:
            c = line[j]
            if c.isspace():
                j += 1
            elif c == "#":
                break
            elif c in "'\"":
                k = j + 1
                while k < n and not (line[k] == c and (k + 1 == n or line[k + 1].isspace())):
                    k += 1
                toks.append("\x00" + line[j + 1:k])
                j = k + 1
            else:
                k = j
                while k < n and not line[k].isspace():
                    k += 1
                toks.append(line[j:k])
                j = k
        i += 1
    return toks


def parse_cif(text: str):
    """Return ``[(block_name, items, loops)]``; loops are ``{tag: [values]}``."""
    blocks = []
    items: Dict[str, str] = {}
    loops: List[Dict[str, List[str]]] = []
    name = ""
    toks = tokenize(text)
    i = 0
    while i < len(toks):
        t = toks[i]
        low = t.lower()
        if low.startswith("data_"):
            if items or loops or name:
                blocks.append((name, items, loops))
            name, items, loops = t[5:], {}, []
            i += 1
        elif low == "loop_":
            i += 1
            tags = []
            while i < len(toks) and toks[i].startswith("_"):
                tags.append(toks[i].lower())
                i += 1
            vals = []
            while i < len(toks):
                v = toks[i]
                lv = v.lower()
                if v.startswith("_") or lv == "loop_" or lv.startswith(("data_", "save_", "global_")):
                    break
                vals.append(v.lstrip("\x00"))
                i += 1
            if tags:
                rows = len(vals) // len(tags)
                loops.append({tg: vals[k::len(tags)][:rows] for k, tg in enumerate(tags)})
        elif t.startswith("_"):
            val = toks[i + 1] if i + 1 < len(toks) else ""
            items[low] = val.lstrip("\x00")
            i += 2
        else:
            i += 1
    if items or loops or name:
        blocks.append((name, items, loops))
    return blocks


class PdCIFFormat(FormatHandler):
    name = "cif"
    description = "Powder CIF (pdCIF)"
    extensions = (".cif",)

    def sniff(self, head: bytes, filename: str = "") -> float:
        t = text_head(head)
        if "data_" in t and "_pd_" in t:
            return 0.9
        return 0.3 if "data_" in t and filename.lower().endswith(".cif") else 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        """Options: ``block`` selects a data block by name or name suffix."""
        want = options.get("block")
        blocks = parse_cif(decode_text(data))
        allitems: Dict[str, str] = {}
        for _n, items, _l in blocks:
            for k, v in items.items():
                allitems.setdefault(k, v)
        p = Pattern()
        for name, items, loops in blocks:
            if want and not (name == want or name.endswith(want) or name.endswith("_" + want.lstrip("_"))):
                continue
            for loop in loops:
                scan = self._loop(loop, items)
                if scan is not None:
                    scan.metadata["block"] = name
                    p.scans.append(scan)
                    if not p.sample:
                        p.sample = items.get("_pd_spec_id", "") or name
        if not p.scans:
            raise FormatError("pdCIF holds no 2-theta / intensity data"
                              + (f" in block {want!r}" if want else ""))
        wl = try_float(allitems.get("_diffrn_radiation_wavelength", "").split("(")[0])
        if wl:
            p.wavelength = Wavelength(alpha1=wl).filled()
        return p

    def _loop(self, cols: Dict[str, List[str]], items) -> Optional[Scan]:
        ytag = next((t for t in Y_TAGS if t in cols), None)
        if ytag is None or not cols[ytag]:
            return None
        xtag = next((t for t in X_TAGS if t in cols), None)
        yv = [_value_su(v) for v in cols[ytag]]
        y = np.array([a for a, _ in yv])
        su = np.array([b if b is not None else np.nan for _, b in yv])
        sigma = su if np.all(np.isfinite(su)) else None
        if xtag:
            x = np.array([_value_su(v)[0] for v in cols[xtag]])
        else:
            mn = try_float(items.get("_pd_meas_2theta_range_min") or items.get("_pd_proc_2theta_range_min"))
            inc = try_float(items.get("_pd_meas_2theta_range_inc") or items.get("_pd_proc_2theta_range_inc"))
            if mn is None or not inc:
                return None
            x = mn + inc * np.arange(y.size)
        unit = CPS if "intensity" in ytag and "counts" not in ytag else COUNTS
        return Scan(x=x, y=y, sigma=sigma, y_unit=unit)

    def dumps(self, pattern: Pattern, scan: int = 0, **_) -> bytes:
        s = pattern.scans[scan]
        w = pattern.wavelength.filled()
        name = re.sub(r"\s+", "_", one_line(pattern.sample) or "xrdconv") or "xrdconv"
        out = [f"data_{name}", "", f"_pd_block_id {name}",
               f"_pd_spec_id '{one_line(pattern.sample)}'"]
        if w.alpha1:
            out.append(f"_diffrn_radiation_wavelength {w.alpha1:.6f}")
        if w.anode:
            out.append(f"_diffrn_radiation_type 'K\\a~1~ {w.anode}'")
        if s.step_time:
            out.append(f"_pd_meas_step_count_time {s.step_time:g}")
        out += [f"_pd_meas_number_of_points {len(s)}",
                f"_pd_meas_2theta_range_min {ang(s.start)}",
                f"_pd_meas_2theta_range_max {ang(s.stop)}",
                f"_pd_meas_2theta_range_inc {ang(s.step)}", "", "loop_",
                "_pd_meas_2theta_scan",
                "_pd_meas_counts_total" if s.y_unit == COUNTS else "_pd_meas_intensity_total"]
        out += [f"{ang(x)} {y:.6g}" for x, y in zip(s.x, s.y)]
        return ("\n".join(out) + "\n").encode("utf-8")


registry.register(PdCIFFormat)
