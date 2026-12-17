"""Generic two/three column text: ``.xy``, ``.xye`` (Mercury) and ``.csv``.

Reading skips comment and header lines and accepts whitespace, comma,
semicolon or tab separators. Columns are 2-theta, intensity and an optional
standard uncertainty.
"""

from __future__ import annotations

from typing import List

import numpy as np

from .._util import ang, decode_text, numbers_in, text_head
from ..base import FormatError, FormatHandler, registry
from ..model import COUNTS, Q, Pattern, Scan, is_q_label


def _decimal_comma(lines: List[str]) -> bool:
    """True for European numbers such as ``41110,0001 0,29`` (no dots)."""
    body = [l for l in lines[1:41] if l.strip()]
    if not body or any("." in l for l in body):
        return False
    return sum(1 for l in body if numbers_in(_fix_comma(l)) is not None) > len(body) // 2 \
        and any("," in l for l in body) and all(";" not in l for l in body) \
        and any(" " in l.strip() or "\t" in l for l in body)


def _fix_comma(line: str) -> str:
    return line.replace(",", ".")


def parse_columns(text: str, min_cols: int = 2):
    """Return (rows, header_lines) where rows are lists of floats.

    Lines that are not purely numeric are collected as header/comment lines.
    Rows with fewer than ``min_cols`` values are ignored.
    """
    rows: List[List[float]] = []
    header: List[str] = []
    lines = text.splitlines()
    if _decimal_comma(lines):
        lines = [_fix_comma(l) for l in lines]
    for line in lines:
        s = line.strip()
        if not s:
            continue
        nums = numbers_in(s)
        if nums is None:
            if not rows:
                header.append(s)
            continue
        if len(nums) >= min_cols:
            rows.append(nums)
    return rows, header


def _comment_value(header: List[str], key: str) -> str:
    for h in header:
        t = h.lstrip("#;! ").strip()
        if t.lower().startswith(key.lower()):
            rest = t[len(key):].lstrip(" :=\t")
            return rest.strip()
    return ""


def _q_header(header: List[str]) -> bool:
    """True when a column header names Q as the first column
    (``# Columns: Q counts`` from xrdconv, or ``Q,Intensity`` in a CSV)."""
    cols = _comment_value(header, "columns")
    if cols:
        return is_q_label(cols.split()[0])
    last = header[-1].lstrip("#;! ") if header else ""
    first = last.replace(",", " ").replace(";", " ").replace("\t", " ").split()
    return bool(first) and is_q_label(" ".join(first[:2]) if len(first) > 1 and first[1].startswith("(") else first[0])


class XYFormat(FormatHandler):
    name = "xy"
    description = "Plain two-column text (2-theta, intensity)"
    extensions = (".xy", ".txt", ".dat", ".asc")
    columns = 2
    delimiter = " "
    any_x_axis = True

    def sniff(self, head: bytes, filename: str = "") -> float:
        if b"\x00" in head[:512]:
            return 0.0
        text = text_head(head)
        all_lines = text.splitlines()
        if len(head) >= 8192:
            all_lines = all_lines[:-1]  # last line may be cut
        if _decimal_comma(all_lines):
            all_lines = [_fix_comma(l) for l in all_lines]
        lines = [l for l in all_lines if l.strip()][:40]
        if not lines:
            return 0.0
        numeric = [numbers_in(l) for l in lines]
        good = [n for n in numeric if n is not None and 2 <= len(n) <= 4]
        if len(good) < max(3, len(lines) // 2):
            return 0.0
        widths = {len(n) for n in good}
        score = 0.3 if len(widths) == 1 else 0.15
        # monotonic x is a strong hint
        xs = [n[0] for n in good]
        if all(b > a for a, b in zip(xs, xs[1:])):
            score += 0.1
        return score

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        rows, header = parse_columns(decode_text(data))
        if not rows:
            raise FormatError("no numeric data columns found")
        width = min(len(r) for r in rows)
        arr = np.array([r[:width] for r in rows], dtype=float)
        sigma = arr[:, 2] if width >= 3 else None
        scan = Scan(x=arr[:, 0], y=arr[:, 1], sigma=sigma, y_unit=COUNTS)
        if _q_header(header):
            scan.x_label = Q
        p = Pattern(scans=[scan])
        p.sample = _comment_value(header, "sample")
        if header:
            p.metadata["header"] = header
        return p

    def dumps(self, pattern: Pattern, header: bool = False, scan: int = 0,
              decimals: int = None, delimiter: str = None, **_) -> bytes:
        """Write one scan.

        Options:
            header: write ``#`` comment lines with sample and wavelength.
            scan: index of the scan to write (``-1`` merges all scans).
            decimals: digits after the point for 2-theta (default: as many as needed).
        """
        s = pattern.merged().scan if scan == -1 else pattern.scans[scan]
        sep = self.delimiter if delimiter is None else delimiter
        out: List[str] = []
        if header:
            out.extend(self._header(pattern, s))
        sig = s.esd() if self.columns >= 3 else None
        for i in range(len(s)):
            cols = [f"{s.x[i]:.{decimals}f}" if decimals is not None else ang(s.x[i]), f"{s.y[i]:.6g}"]
            if sig is not None:
                cols.append(f"{sig[i]:.6g}")
            out.append(sep.join(cols))
        return ("\n".join(out) + "\n").encode("utf-8")

    def _header(self, p: Pattern, s: Scan) -> List[str]:
        h = []
        if p.sample:
            h.append(f"# Sample: {p.sample}")
        w = p.wavelength
        if w.anode:
            h.append(f"# Anode: {w.anode}")
        if is_q_label(s.x_label) and s.metadata.get("q_wavelength"):
            h.append(f"# Wavelength: {s.metadata['q_wavelength']:g}")
        elif w.alpha1:
            h.append(f"# Wavelength: {w.alpha1}")
        if s.step_time:
            h.append(f"# Step time: {s.step_time}")
        h.append(f"# Columns: {s.x_label} {s.y_unit}" + (" esd" if self.columns >= 3 else "")
                 + (" (Q in 1/A)" if is_q_label(s.x_label) else ""))
        return h


class XYEFormat(XYFormat):
    name = "xye"
    description = "Three-column text (2-theta, intensity, esd), e.g. Mercury XYE"
    extensions = (".xye",)
    columns = 3

    def sniff(self, head: bytes, filename: str = "") -> float:
        base = super().sniff(head, filename)
        if not base:
            return 0.0
        lines = [numbers_in(l) for l in text_head(head).splitlines()[:-1]]
        good = [n for n in lines if n]
        return base + (0.02 if good and all(len(n) == 3 for n in good) else -0.02)


class CSVFormat(XYFormat):
    name = "csv"
    description = "Comma-separated values with a header row"
    extensions = (".csv",)
    delimiter = ","

    def sniff(self, head: bytes, filename: str = "") -> float:
        base = super().sniff(head, filename)
        return base + 0.03 if base and b"," in head else base * 0.5

    def dumps(self, pattern: Pattern, header: bool = True, **kw) -> bytes:
        body = super().dumps(pattern, header=False, **kw).decode()
        s = pattern.scans[kw.get("scan", 0)] if kw.get("scan", 0) != -1 else pattern.merged().scan
        first = f"{s.x_label},{'Intensity (' + s.y_unit + ')'}\n" if header else ""
        return (first + body).encode("utf-8")


registry.register(XYFormat)
registry.register(XYEFormat)
registry.register(CSVFormat)
