"""Write every writable format, read it back and compare."""

import io

import numpy as np
import pytest

import xrdconv
from xrdconv import Pattern, Scan, Wavelength, registry

WRITABLE = [h.name for h in registry if h.can_write]

# Formats that store integer counts or round them
ROUNDING = {"philips_rd": 0.02, "gsas": 0.5, "philips_udf": 0.5, "gsas_esd": 0.01}


def make_pattern(n=200, start=5.0, step=0.02, scans=1):
    rng = np.random.default_rng(0)
    p = Pattern(sample="Quartz test", comment="unit test",
                wavelength=Wavelength.from_anode("Cu"))
    for k in range(scans):
        s0 = start + k * (n * step + 1)
        x = s0 + step * np.arange(n)
        y = 100 + 5000 * np.exp(-((x - (s0 + n * step / 2)) ** 2) / 0.05) + rng.integers(0, 50, n)
        p.scans.append(Scan(x=x, y=y.astype(float), step_time=1.5))
    return p


@pytest.mark.parametrize("name", WRITABLE)
def test_roundtrip(name):
    h = registry.get(name)
    p = make_pattern()
    data = h.dumps(p)
    q = h.loads(data, "file" + h.extensions[0])
    assert len(q.scans) >= 1
    s, r = p.scan, q.scan.as_counts() if q.scan.step_time else q.scan
    assert len(r) == len(s)
    np.testing.assert_allclose(r.x, s.x, atol=1e-3)
    tol = ROUNDING.get(name, 1e-3)
    if name == "philips_rd":
        np.testing.assert_allclose(r.y, s.y, rtol=tol, atol=1)
    else:
        np.testing.assert_allclose(r.y, s.y, rtol=1e-5, atol=tol)


@pytest.mark.parametrize("name", WRITABLE)
def test_detection(name):
    h = registry.get(name)
    data = h.dumps(make_pattern())
    found = registry.detect(data[:8192], "file" + h.extensions[0])
    # Several plain-text formats are legitimately ambiguous without a name.
    same_family = {
        "xy": {"xy", "xye", "csv"}, "xye": {"xy", "xye"}, "csv": {"csv", "xy"},
        "riet7": {"riet7", "dbws"}, "gsas": {"gsas"}, "fxye": {"fxye"},
    }
    assert found.name in same_family.get(name, {name})


@pytest.mark.parametrize("name", [h.name for h in registry if h.can_write and h.multi_scan])
def test_multi_scan(name):
    h = registry.get(name)
    p = make_pattern(scans=3)
    q = h.loads(h.dumps(p), "f" + h.extensions[0])
    assert len(q.scans) == 3
    for a, b in zip(p.scans, q.scans):
        np.testing.assert_allclose(b.x, a.x, atol=1e-3)
        np.testing.assert_allclose(b.as_counts().y, a.y, rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize("name", ["bruker_raw", "xrdml", "rigaku_ras", "rigaku_rasx",
                                  "uxd", "philips_udf", "rigaku_asc", "bruker_brml"])
def test_wavelength_and_sample_kept(name):
    h = registry.get(name)
    q = h.loads(h.dumps(make_pattern()))
    assert q.wavelength.alpha1 == pytest.approx(1.540598, abs=1e-4)
    assert q.sample == "Quartz test"


def test_step_time_kept_raw():
    h = registry.get("bruker_raw")
    q = h.loads(h.dumps(make_pattern()))
    assert q.scan.step_time == pytest.approx(1.5)


def test_convert_paths(tmp_path):
    src = tmp_path / "a.raw"
    xrdconv.write(make_pattern(), src)
    out = tmp_path / "a.xrdml"
    xrdconv.convert(src, out)
    p = xrdconv.read(out)
    assert p.source_format == "xrdml"
    assert len(p.scan) == 200
    out.rename(tmp_path / "b.xrdml")
    files = xrdconv.convert_many([src, tmp_path / "b.xrdml"], "xy", tmp_path / "xy")
    assert [f.name for f in files] == ["a.xy", "b.xy"]


def test_convert_many_no_overwrite(tmp_path):
    src = tmp_path / "a.raw"
    xrdconv.write(make_pattern(), src)
    xrdconv.convert_many([src], "xy")
    with pytest.raises(FileExistsError):
        xrdconv.convert_many([src], "xy")
    xrdconv.convert_many([src], "xy", overwrite=True)


def test_file_objects():
    buf = io.BytesIO()
    xrdconv.write(make_pattern(), buf, format="xrdml")
    p = xrdconv.read(buf.getvalue())
    assert p.source_format == "xrdml"


def test_uneven_steps_rejected_by_grid_formats():
    p = Pattern.single(x=[1, 2, 4, 8], y=[1, 2, 3, 4])
    with pytest.raises(xrdconv.FormatError):
        registry.get("bruker_raw").dumps(p)
    # XY keeps uneven grids
    q = registry.get("xy").loads(registry.get("xy").dumps(p))
    np.testing.assert_allclose(q.x, [1, 2, 4, 8])


def test_cps_to_counts_on_write():
    p = Pattern.single(x=[10, 10.1, 10.2, 10.3], y=[10, 20, 30, 40], step_time=2.0, y_unit="cps")
    q = registry.get("bruker_raw").loads(registry.get("bruker_raw").dumps(p))
    np.testing.assert_allclose(q.y, [20, 40, 60, 80])


def test_merged():
    p = make_pattern(scans=2).merged()
    assert len(p.scans) == 1 and len(p.scan) == 400


def test_cli(tmp_path, capsys):
    from xrdconv.cli import main

    src = tmp_path / "a.raw"
    xrdconv.write(make_pattern(), src)
    assert main(["convert", str(src), "-o", str(tmp_path / "b.xrdml")]) == 0
    assert main(["convert", str(src), "--to", "xy", "-o", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "a.xy").exists()
    assert main(["info", str(tmp_path / "b.xrdml")]) == 0
    assert "xrdml" in capsys.readouterr().out
    assert main(["formats"]) == 0
