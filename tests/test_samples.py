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


# -- the experimental reference corpus (samples/XRD_reference_corpus) ----------

CORPUS = ROOT / "XRD_reference_corpus"
CORPUS_MANIFEST = CORPUS / "manifest.json"
# XRDML 2.x counts are multiplied by the attenuation factors on reading; the
# corpus keeps the stored counts, so this one is compared on x only.
ATTENUATED = {"fixtures/panalytical/xrdml/panalytical_attenuator.xrdml"}
CORPUS_CASES = []
if CORPUS_MANIFEST.exists():
    for _e in json.loads(CORPUS_MANIFEST.read_text())["entries"]:
        for _k, _prof in enumerate(_e["profiles"]):
            CORPUS_CASES.append((_e["path"], _k, _prof))


@pytest.mark.skipif(not CORPUS_MANIFEST.exists(), reason="reference corpus not present")
@pytest.mark.parametrize("path,k,prof", CORPUS_CASES, ids=[f"{c[0]}#{c[1]}" for c in CORPUS_CASES])
def test_reference_corpus(path, k, prof):
    if path.endswith(".nxs"):
        pytest.importorskip("h5py")
    ref = np.loadtxt(CORPUS / prof["reference_csv"], delimiter=",", skiprows=1, ndmin=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = xrdconv.read(CORPUS / path)
    # profiles are listed in file order; files with one scan per profile map 1:1
    s = p.scans[k] if len(p.scans) > k and len(p.scans[k]) == len(ref) else \
        next(s for s in p.scans if len(s) == len(ref))
    np.testing.assert_allclose(s.x, ref[:, 0], atol=1e-4, rtol=0)
    if path not in ATTENUATED:
        np.testing.assert_allclose(s.y, ref[:, 1], rtol=1e-6, atol=1e-6)


SHIMADZU = ROOT / "20250808_PSVK_2p4MBA_5-40_2_0p6.RAW"


@pytest.mark.skipif(not SHIMADZU.exists(), reason="Shimadzu sample not present")
@pytest.mark.parametrize("suffix", [".RAW", ".ORG"])
def test_shimadzu_sample(suffix):
    p = xrdconv.read(SHIMADZU.with_suffix(suffix))
    assert p.source_format == "shimadzu_raw"
    s = p.scan
    assert len(s) == 1751 and s.start == 5.0 and abs(s.stop - 40.0) < 1e-9
    assert s.step_time == 2.0 and p.wavelength.anode == "Cu"
    assert s.y.max() == p.metadata["max_count"] == 6342
