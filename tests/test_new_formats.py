"""Synthetic tests for Shimadzu RAW, XPowder PLV, Excel, NeXus and gzip input."""

import gzip
import io
import struct

import numpy as np
import pytest

import xrdconv
from xrdconv import FormatError, Pattern, Scan, Wavelength


def shimadzu_bytes(y, start=5.0, step=0.02, speed=0.6, preset=2.0):
    n = len(y)
    h = bytearray(968)
    h[0:12] = b"Shimadzu XRD"
    h[0x10:0x17] = b"Ver 4.5"
    struct.pack_into("<I", h, 0x20, 1)
    struct.pack_into("<I", h, 0x34, 4 * n)
    struct.pack_into("<I", h, 0x44, 1754502415)
    h[0x4C:0x52] = b"Sample"
    h[0xDC:0xDE] = b"Cu"
    struct.pack_into("<I", h, 0xE0, 154060)
    struct.pack_into("<I", h, 0xF4, 400)
    struct.pack_into("<I", h, 0xF8, 300)
    struct.pack_into("<i", h, 0x12C, round(start * 1e4))
    struct.pack_into("<i", h, 0x130, round((start + step * (n - 1)) * 1e4))
    struct.pack_into("<i", h, 0x134, round(step * 1e4))
    struct.pack_into("<i", h, 0x140, round(preset * 1e4))
    struct.pack_into("<f", h, 0x144, speed)
    struct.pack_into("<I", h, 0x270, n)
    struct.pack_into("<I", h, 0x278, int(max(y)))
    return bytes(h) + np.asarray(y, "<i4").tobytes()


def test_shimadzu_synthetic():
    y = [10, 20, 30, 25, 15]
    p = xrdconv.read(shimadzu_bytes(y))
    assert p.source_format == "shimadzu_raw"
    np.testing.assert_allclose(p.x, [5.0, 5.02, 5.04, 5.06, 5.08])
    np.testing.assert_array_equal(p.y, y)
    assert p.scan.step_time == 2.0
    assert p.wavelength.alpha1 == pytest.approx(1.5406)
    assert p.metadata["tube_voltage_kV"] == 40.0


def test_shimadzu_inconsistent_header_is_refused():
    data = bytearray(shimadzu_bytes([1, 2, 3]))
    struct.pack_into("<I", data, 0x270, 4)  # wrong point count
    with pytest.raises(FormatError):
        xrdconv.read(bytes(data))


def test_shimadzu_not_written():
    with pytest.raises(KeyError):
        xrdconv.registry.for_writing("shimadzu_raw")


def test_plv_legacy():
    text = '"Title"\r\n2.5\r\n.05\r\n1.54051\r\n10\r\n12\r\n14\r\n'
    p = xrdconv.registry.get("plv").loads(text.encode(), "a.plv")
    np.testing.assert_allclose(p.x, [2.5, 2.55, 2.6])
    np.testing.assert_allclose(p.y, [10, 12, 14])
    assert p.sample == "Title" and p.wavelength.anode == "Cu"
    assert xrdconv.registry.detect(text.encode(), "a.plv").name == "plv"


def test_plv_v2_single_column():
    lines = ["XPowder diffraction software. PLV file format Ver. 2.0", "Sample= S",
             "Start 2-theta scan=    2.900", "Step size= 0.04", "Scan step time(sec)= 0.10",
             "Anode= Cu", "K-Alpha 1= 1.54051", "Data", "15", "16", "17"]
    p = xrdconv.read("\r\n".join(lines).encode())
    assert p.source_format == "plv"
    np.testing.assert_allclose(p.x, [2.9, 2.94, 2.98])
    assert p.scan.step_time == 0.1


def test_gzip_input(tmp_path):
    y = [10, 20, 30, 25, 15]
    f = tmp_path / "scan.raw.gz"
    f.write_bytes(gzip.compress(shimadzu_bytes(y)))
    p = xrdconv.read(f)
    assert p.source_format == "shimadzu_raw"
    np.testing.assert_array_equal(p.y, y)
    assert xrdconv.detect_format(f).name == "shimadzu_raw"


def test_xlsx_header_and_sheets():
    p = Pattern(scans=[Scan(x=[1, 2, 3], y=[4, 5, 6]), Scan(x=[7, 8], y=[9, 10], sigma=[1, 1])],
                sample="S")
    h = xrdconv.registry.get("xlsx")
    data = h.dumps(p)
    q = h.loads(data, "a.xlsx")
    np.testing.assert_allclose(q.x, [1, 2, 3])
    assert len(q.scans) == 2
    assert q.scan.metadata["column_labels"][0] == "2Theta"
    r = h.loads(data, "a.xlsx", sheet=2)
    np.testing.assert_allclose(r.y, [9, 10])
    np.testing.assert_allclose(r.scan.sigma, [1, 1])
    assert xrdconv.detect_format(data).name == "xlsx"


def test_nexus_roundtrip_via_h5py():
    h5py = pytest.importorskip("h5py")
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        f.attrs["default"] = "entry"
        e = f.create_group("entry")
        e.attrs["NX_class"] = "NXentry"
        e.attrs["default"] = "data"
        d = e.create_group("data")
        d.attrs.update({"NX_class": "NXdata", "signal": "counts", "axes": "two_theta"})
        d["two_theta"] = np.linspace(10, 20, 11)
        d["counts"] = np.arange(11.0)
        s = e.create_group("instrument/source")
        s.attrs["NX_class"] = "NXsource"
        s["k_alpha_one"] = 1.5406
        s["xray_tube_material"] = "Cu"
    p = xrdconv.read(buf.getvalue())
    assert p.source_format == "nexus"
    np.testing.assert_allclose(p.x, np.linspace(10, 20, 11))
    assert p.wavelength.anode == "Cu"
