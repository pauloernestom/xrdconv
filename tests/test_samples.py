"""Checks against the real-instrument sample corpus.

The corpus lives outside the package (``../samples`` next to this project,
or the folder named by ``XRDCONV_SAMPLES``); the tests are skipped without it.
``data/formats/manifest.json`` gives, for each file, the expected x/y arrays.
"""

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pytest

import xrdconv

ROOT = Path(os.environ.get("XRDCONV_SAMPLES", Path(__file__).resolve().parents[2] / "samples"))
FORMATS = ROOT / "data" / "formats"
MANIFEST = FORMATS / "manifest.json"

pytestmark = pytest.mark.skipif(not MANIFEST.exists(), reason="sample corpus not present")

CASES = json.loads(MANIFEST.read_text())["fixtures"] if MANIFEST.exists() else []


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_manifest_case(case):
    ref = np.loadtxt(FORMATS / case["reference"], delimiter=",", skiprows=1, ndmin=2)
    opts = {"block": case["block"]} if case["block"] else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = xrdconv.read(FORMATS / case["path"], **opts)  # format auto-detected
    s = p.scans[case["scan"]]
    assert len(s) == case["points"] == len(ref)
    atol = max(case["atol"], 1e-9)
    np.testing.assert_allclose(s.x, ref[:, 0], rtol=case["rtol"], atol=atol)
    np.testing.assert_allclose(s.y, ref[:, 1], rtol=case["rtol"], atol=atol)


LOOSE = {
    "BT86.raw": ("bruker_raw", 1, 2374),
    "BT86_.UXD": ("uxd", 1, 2374),
    "Cu3Au-1.raw": ("bruker_raw", 1, 3901),
    "format1.raw": ("bruker_raw", 3, 101),
    "empyrean.xrdml": ("xrdml", 1, 196),
    "1517474.cif": ("cif", 1, 3296),
    "PSI_DMC.dat": ("psi_dmc", 1, 3200),
    "D1A5.dat": ("riet7", 1, 1680),
    "xy_text.txt": ("xy", 1, 4001),
    "with_sigma.txt": ("xy", 1, 3),
}


@pytest.mark.parametrize("name", sorted(LOOSE))
def test_loose_files(name):
    path = ROOT / name
    if not path.exists():
        pytest.skip("file missing")
    fmt, nscans, npts = LOOSE[name]
    p = xrdconv.read(path)
    assert p.source_format == fmt
    assert len(p.scans) == nscans and len(p.scan) == npts


def test_raw_and_uxd_exports_agree():
    a, b = ROOT / "BT86.raw", ROOT / "BT86_.UXD"
    if not (a.exists() and b.exists()):
        pytest.skip("files missing")
    pa, pb = xrdconv.read(a), xrdconv.read(b)
    np.testing.assert_allclose(pa.x, pb.x, atol=1e-3)
    np.testing.assert_allclose(pa.y, pb.y)


REAL = ["BT86.raw", "format1.raw", "empyrean.xrdml", "data/formats/real/rigaku_nims.ras",
        "data/formats/real/bruker_absorber.brml", "data/formats/real/rigaku_powder.rasx",
        "data/bruker_raw/bruker4_v5converter.raw"]


@pytest.mark.parametrize("src", REAL)
@pytest.mark.parametrize("fmt", [h.name for h in xrdconv.registry if h.can_write])
def test_real_files_convert_everywhere(src, fmt):
    path = ROOT / src
    if not path.exists():
        pytest.skip("file missing")
    p = xrdconv.read(path)
    h = xrdconv.registry.get(fmt)
    s = p.scan
    if not s.is_equidistant() and fmt not in ("xy", "xye", "csv", "chi", "cif", "xrdml",
                                                "fxye", "rigaku_ras", "rigaku_rasx", "bruker_brml"):
        pytest.skip("grid format needs an equidistant scan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = h.loads(h.dumps(p), "f" + h.extensions[0])
    assert len(q.scan) == len(s)
    np.testing.assert_allclose(q.scan.x, s.x, atol=2e-3)
