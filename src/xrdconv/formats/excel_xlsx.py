"""Excel workbook ``.xlsx`` (Office Open XML), read and written with the
standard library only.

Reading makes one scan from every worksheet that holds data (or from one
sheet, with ``sheet=`` a name or a 1-based index). A sheet's first two numeric
columns are 2-theta and intensity; a third numeric column, when present, is
read as the uncertainty. Text rows
above the numbers become the column labels. Writing makes one sheet per scan
with a header row.
"""

from __future__ import annotations

import io
import posixpath
import re
import zipfile
from typing import Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

from .._util import one_line
from ..base import FormatError, FormatHandler, registry
from ..model import COUNTS, Q, Pattern, Scan, is_q_label

_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PKG_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_COL_RE = re.compile(r"([A-Z]+)")


def _col_index(ref: str) -> int:
    m = _COL_RE.match(ref or "")
    if not m:
        return -1
    n = 0
    for ch in m.group(1):
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def _col_name(i: int) -> str:
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


class ExcelXLSXFormat(FormatHandler):
    name = "xlsx"
    description = "Excel workbook (.xlsx)"
    extensions = (".xlsx",)
    any_x_axis = True
    binary = True
    multi_scan = True

    def sniff(self, head: bytes, filename: str = "") -> float:
        if not head.startswith(b"PK\x03\x04"):
            return 0.0
        if b"xl/" in head or b"[Content_Types].xml" in head and filename.lower().endswith(".xlsx"):
            return 0.9
        return 0.0

    # -- reading ---------------------------------------------------------------
    def loads(self, data: bytes, filename: str = "", sheet=None, **options) -> Pattern:
        try:
            z = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile as e:
            raise FormatError(f"xlsx: not a zip archive ({e})") from None
        with z:
            names = set(z.namelist())
            if "xl/workbook.xml" not in names:
                raise FormatError("xlsx: no xl/workbook.xml (not an Excel workbook)")
            shared = self._shared_strings(z, names)
            sheets = self._sheets(z, names)
            if not sheets:
                raise FormatError("xlsx: workbook has no worksheets")
            if sheet is None:
                chosen = sheets
            elif isinstance(sheet, int) or str(sheet).isdigit():
                k = int(sheet) - 1
                if not 0 <= k < len(sheets):
                    raise FormatError(f"xlsx: sheet {sheet} does not exist ({len(sheets)} sheets)")
                chosen = [sheets[k]]
            else:
                chosen = [s for s in sheets if s[0] == str(sheet)]
                if not chosen:
                    raise FormatError(f"xlsx: no sheet named {sheet!r}; sheets: {', '.join(s[0] for s in sheets)}")
            p = Pattern()
            p.metadata["sheets"] = [s[0] for s in sheets]
            for title, path in chosen:
                scan = self._scan(self._rows(z.read(path), shared), title)
                if scan is not None:
                    p.scans.append(scan)
        if not p.scans:
            raise FormatError("xlsx: no sheet holds two numeric columns")
        p.metadata["sheet"] = p.scans[0].metadata["sheet"]
        return p

    @staticmethod
    def _scan(rows, title: str) -> Optional[Scan]:
        """The first block of rows with two numeric columns, as one scan."""
        numeric: List[List[float]] = []
        labels: List[str] = []
        cols: Optional[List[int]] = None
        for row in rows:
            nums = {c: v for c, v in row.items() if isinstance(v, float)}
            if cols is None:
                if len(nums) >= 2:
                    cols = sorted(nums)[:3]
                else:
                    texts = [str(row[c]) for c in sorted(row) if not isinstance(row[c], float)]
                    if texts:
                        labels = texts
                    continue
            if all(c in nums for c in cols[:2]):
                numeric.append([nums.get(c, float("nan")) for c in cols])
            elif numeric:
                break  # the data block has ended
        if not numeric:
            return None
        sigma = None
        if len(cols) == 3 and all(r[2] == r[2] for r in numeric):
            sigma = [r[2] for r in numeric]
        scan = Scan(x=[r[0] for r in numeric], y=[r[1] for r in numeric], sigma=sigma, y_unit=COUNTS)
        scan.metadata["sheet"] = title
        if labels and is_q_label(labels[0]):
            scan.x_label = Q
        if labels:
            scan.metadata["column_labels"] = labels
        return scan

    @staticmethod
    def _shared_strings(z: zipfile.ZipFile, names) -> List[str]:
        if "xl/sharedStrings.xml" not in names:
            return []
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        return ["".join(t.text or "" for t in si.iter(_NS + "t")) for si in root.iter(_NS + "si")]

    @staticmethod
    def _sheets(z: zipfile.ZipFile, names) -> List[Tuple[str, str]]:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        targets: Dict[str, str] = {}
        if "xl/_rels/workbook.xml.rels" in names:
            rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
            for r in rels.iter(_PKG_REL + "Relationship"):
                t = r.get("Target", "")
                t = t.lstrip("/") if t.startswith("/") else posixpath.normpath(posixpath.join("xl", t))
                targets[r.get("Id")] = t
        out = []
        for i, s in enumerate(wb.iter(_NS + "sheet")):
            path = targets.get(s.get(_REL + "id"), f"xl/worksheets/sheet{i + 1}.xml")
            if path in names:
                out.append((s.get("name", f"Sheet{i + 1}"), path))
        return out

    @staticmethod
    def _rows(xml: bytes, shared: List[str]) -> List[Dict[int, object]]:
        rows = []
        for row in ET.fromstring(xml).iter(_NS + "row"):
            cells: Dict[int, object] = {}
            for k, c in enumerate(row.iter(_NS + "c")):
                col = _col_index(c.get("r", "")) if c.get("r") else k
                t = c.get("t", "n")
                v = c.find(_NS + "v")
                if t == "s" and v is not None:
                    val: object = shared[int(v.text)]
                elif t == "inlineStr":
                    val = "".join(x.text or "" for x in c.iter(_NS + "t"))
                elif t in ("str", "e", "b") or v is None or v.text is None:
                    val = v.text if v is not None and v.text else ""
                else:
                    try:
                        val = float(v.text)
                    except ValueError:
                        val = v.text
                if val != "":
                    cells[col] = val
            if cells:
                rows.append(cells)
        return rows

    # -- writing ---------------------------------------------------------------
    def dumps(self, pattern: Pattern, **_) -> bytes:
        sheets = []
        used = set()
        for i, s in enumerate(pattern.scans):
            name = f"Scan {i + 1}" if len(pattern.scans) > 1 else (one_line(pattern.sample)[:31] or "Data")
            name = re.sub(r"[\[\]:*?/\\]", "_", name) or f"Sheet{i + 1}"
            while name in used:
                name = name[:28] + f"_{i + 1}"
            used.add(name)
            head = ["Q (1/A)" if is_q_label(s.x_label) else (s.x_label or "2Theta"), f"Intensity ({s.y_unit})"]
            cols = [s.x, s.y]
            if s.sigma is not None:
                head.append("Sigma")
                cols.append(s.sigma)
            rows = ["<row r=\"1\">" + "".join(
                f'<c r="{_col_name(c)}1" t="inlineStr"><is><t>{escape(h)}</t></is></c>' for c, h in enumerate(head)
            ) + "</row>"]
            for r in range(len(s)):
                rows.append(f'<row r="{r + 2}">' + "".join(
                    f'<c r="{_col_name(c)}{r + 2}"><v>{float(col[r])!r}</v></c>' for c, col in enumerate(cols)
                ) + "</row>")
            sheets.append((name, rows))

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                '<Default Extension="xml" ContentType="application/xml"/>'
                '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                + "".join(f'<Override PartName="/xl/worksheets/sheet{i + 1}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                          for i in range(len(sheets)))
                + "</Types>"))
            z.writestr("_rels/.rels", (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
                "</Relationships>"))
            z.writestr("xl/workbook.xml", (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
                + "".join(f'<sheet name="{escape(n, {chr(34): "&quot;"})}" sheetId="{i + 1}" r:id="rId{i + 1}"/>'
                          for i, (n, _r) in enumerate(sheets))
                + "</sheets></workbook>"))
            z.writestr("xl/_rels/workbook.xml.rels", (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                + "".join(f'<Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i + 1}.xml"/>'
                          for i in range(len(sheets)))
                + "</Relationships>"))
            for i, (_n, rows) in enumerate(sheets):
                z.writestr(f"xl/worksheets/sheet{i + 1}.xml", (
                    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                    '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
                    + "".join(rows) + "</sheetData></worksheet>"))
        return buf.getvalue()


registry.register(ExcelXLSXFormat)
