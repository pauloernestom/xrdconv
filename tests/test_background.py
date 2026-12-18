"""Background estimation: SNIP, iterative polynomial, anchor points."""

import numpy as np
import pytest

import xrdconv
from xrdconv import Pattern, Wavelength
from xrdconv.background import anchor_points
from xrdconv.cli import main

PEAKS = [(20.9, 800, 0.12), (26.6, 3000, 0.10), (36.5, 400, 0.12), (39.5, 300, 0.12),
         (40.3, 200, 0.12), (42.5, 250, 0.13), (45.8, 200, 0.13), (50.1, 600, 0.14),
         (54.9, 200, 0.15), (59.9, 500, 0.15), (64.0, 100, 0.16), (67.7, 350, 0.17),
         (68.1, 250, 0.17), (68.3, 300, 0.17), (73.5, 100, 0.18), (75.6, 150, 0.18)]
# positions well away from every peak
BETWEEN = [12, 15, 18, 24, 31, 34, 47, 57, 62, 71, 78]


def synthetic(scale=1.0, seed=1, step=0.02, background="exp"):
    """Quartz-like peaks on a known background, with Poisson noise."""
    rng = np.random.default_rng(seed)
    x = np.arange(10, 80 + step / 2, step)
    if background == "exp":
        bg = scale * (300 * np.exp(-x / 25) + 80 + 0.5 * x)
    else:  # a cubic
        t = (x - 45) / 35
        bg = scale * (150 + 60 * t - 40 * t ** 2 + 25 * t ** 3)
    sig = sum(a * np.exp(-4 * np.log(2) * (x - c) ** 2 / w ** 2) for c, a, w in PEAKS)
    y = rng.poisson(bg + sig).astype(float)
    return x, y, bg, sig


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


@pytest.mark.parametrize("background", ["exp", "cubic"])
def test_snip_recovers_background(background):
    x, y, bg, _ = synthetic(background=background)
    est = xrdconv.snip_background(x, y)
    noise = np.sqrt(bg).mean()
    assert rms(est - bg) < 0.4 * noise
    assert abs(np.mean(est - bg)) < 0.2 * noise


def test_snip_peak_areas_survive():
    x, y, bg, sig = synthetic()
    net = y - xrdconv.snip_background(x, y)
    for c, a, w in PEAKS[:3]:
        m = np.abs(x - c) < 2 * w
        assert net[m].sum() == pytest.approx(sig[m].sum(), rel=0.08)


def test_snip_options():
    x, y, bg, _ = synthetic()
    noise = np.sqrt(bg).mean()
    for kw in ({"width": 1.0}, {"width": 4.0}, {"lls": False}, {"iterations": 40},
               {"decreasing": False}):
        assert rms(xrdconv.snip_background(x, y, **kw) - bg) < 0.5 * noise, kw
    # without the noise offset SNIP sits at the bottom of the noise
    low = xrdconv.snip_background(x, y, offset=False)
    assert np.mean(low - bg) < -0.3 * noise
    with pytest.raises(ValueError):
        xrdconv.snip_background(x, y, width=-1)


def test_snip_flat_and_short():
    x = np.linspace(0, 10, 101)
    assert np.allclose(xrdconv.snip_background(x, np.full_like(x, 7.0)), 7.0)
    assert np.allclose(xrdconv.snip_background([1, 2], [3, 4]), [3, 4])
    # negative values (already subtracted data) are fine
    y = -5 + np.exp(-((x - 5) ** 2) / 0.05) * 100
    assert np.allclose(xrdconv.snip_background(x, y, width=2), -5, atol=0.5)


@pytest.mark.parametrize("order", [3, 4, 5, 6])
def test_poly_recovers_background(order):
    x, y, bg, _ = synthetic()
    est = xrdconv.poly_background(x, y, order)
    noise = np.sqrt(bg).mean()
    assert rms(est - bg) < 0.4 * noise


def test_poly_exact_polynomial():
    x = np.linspace(5, 90, 2000)
    bg = 100 + 2 * x - 0.01 * x ** 2
    y = bg + 500 * np.exp(-((x - 40) ** 2) / 0.02) + 300 * np.exp(-((x - 60) ** 2) / 0.05)
    assert np.allclose(xrdconv.poly_background(x, y, 2), bg, atol=0.5)
    with pytest.raises(ValueError):
        xrdconv.poly_background(x, y, -1)


def test_auto_background_dispatch():
    x, y, bg, _ = synthetic()
    assert np.allclose(xrdconv.auto_background(x, y), xrdconv.snip_background(x, y))
    assert np.allclose(xrdconv.auto_background(x, y, "poly", order=5),
                       xrdconv.poly_background(x, y, 5))
    with pytest.raises(ValueError, match="unknown background method"):
        xrdconv.auto_background(x, y, "magic")


def test_anchor_points_snap():
    x = np.arange(0, 10.001, 0.01)
    y = 50 + 2 * x
    a = anchor_points(x, y, [2.0, (5.0, 99.0), 8.0, 2.0])
    assert a.shape == (3, 2)                       # duplicate 2.0 dropped, sorted
    assert a[:, 0].tolist() == [2.0, 5.0, 8.0]
    assert a[0, 1] == pytest.approx(54.0, abs=0.05)  # local intensity
    assert a[1, 1] == 99.0                         # given pair kept
    # median ignores one spike at the click
    y2 = y.copy()
    y2[200] = 1e6
    assert anchor_points(x, y2, [2.0])[0, 1] == pytest.approx(54.0, abs=0.05)
    assert anchor_points(x, y2, [2.0], snap="min")[0, 1] == pytest.approx(53.9, abs=0.03)
    with pytest.raises(ValueError, match="outside"):
        anchor_points(x, y, [20.0])
    with pytest.raises(ValueError, match="snap"):
        anchor_points(x, y, [2.0], snap="max")


@pytest.mark.parametrize("order", [3, 4, 5])
def test_points_recover_background(order):
    x, y, bg, _ = synthetic(background="cubic")
    est = xrdconv.fit_background_points(x, y, BETWEEN, order)
    noise = np.sqrt(bg).mean()
    assert rms(est - bg) < 0.4 * noise


def test_points_order_is_clamped():
    x = np.linspace(10, 80, 701)
    y = 100 + x
    one = xrdconv.fit_background_points(x, y, [20.0], order=5)
    assert np.allclose(one, 120.0)                 # one point: a constant
    two = xrdconv.fit_background_points(x, y, [20.0, 60.0], order=5)
    assert np.allclose(two, y)                     # two points: the line through them
    exact = xrdconv.fit_background_points(x, y, [(10, 1), (45, 2), (80, 1)], order=2)
    assert exact[0] == pytest.approx(1) and exact[350] == pytest.approx(2)
    with pytest.raises(ValueError):
        xrdconv.fit_background_points(x, y, [])


def cu(x, y, **kw):
    return Pattern.single(x, y, step_time=2.0, sample="Quartz",
                          wavelength=Wavelength.from_anode("Cu"), **kw)


def test_remove_background_pattern():
    x, y, bg, _ = synthetic()
    p = cu(x, y)
    net, curve = xrdconv.remove_background(p)
    assert np.allclose(net.y + curve.y, p.y)
    assert np.allclose(net.scan.sigma, np.sqrt(y))     # counting errors kept
    assert net.metadata["background"]["method"] == "snip"
    assert curve.sample == "Quartz (background)"
    assert p.scan.sigma is None and np.allclose(p.y, y)   # input untouched
    assert net.wavelength.anode == "Cu" and net.scan.step_time == 2.0

    net2, _ = xrdconv.remove_background(p, points=BETWEEN, order=3)
    info = net2.metadata["background"]
    assert info["method"] == "points" and info["order"] == 3 and len(info["points"]) == len(BETWEEN)

    net3, curve3 = xrdconv.remove_background(p, method="poly", order=5)
    assert net3.metadata["background"] == {"method": "poly", "order": 5}
    assert np.allclose(curve3.y, xrdconv.poly_background(x, y, 5))

    clipped, _ = xrdconv.remove_background(p, clip=True)
    assert clipped.y.min() >= 0


def test_remove_background_multi_scan():
    x, y, _, _ = synthetic()
    a, b = x < 45, x >= 45
    p = Pattern(scans=[xrdconv.Scan(x[a], y[a]), xrdconv.Scan(x[b], y[b])])
    net, curve = xrdconv.remove_background(p, points=BETWEEN)
    assert len(net.scans) == 2 and len(net.metadata["background"]["points"]) == 2
    with pytest.raises(ValueError, match="no background points"):
        xrdconv.remove_background(p, points=[12, 20])


def test_subtract_background_inputs():
    x = np.linspace(10, 20, 11)
    p = cu(x, np.full_like(x, 10.0))
    assert np.allclose(xrdconv.subtract_background(p, np.full_like(x, 4.0)).y, 6.0)
    assert np.allclose(xrdconv.subtract_background(p, [np.full_like(x, 4.0)]).y, 6.0)
    assert np.allclose(xrdconv.subtract_background(p, p).y, 0.0)
    with pytest.raises(ValueError):
        xrdconv.subtract_background(p, np.zeros(3))
    with pytest.raises(ValueError):
        xrdconv.subtract_background(p, [np.zeros(11), np.zeros(11)])


def test_subtracted_pattern_writes(tmp_path):
    x, y, _, _ = synthetic()
    net, curve = xrdconv.remove_background(cu(x, y))
    for ext in (".xy", ".xye", ".xrdml", ".raw"):
        xrdconv.write(net, tmp_path / ("net" + ext))
        back = xrdconv.read(tmp_path / ("net" + ext))
        assert np.allclose(back.y, net.y, rtol=1e-4, atol=1e-2), ext
    xrdconv.write(curve.to_q(), tmp_path / "bg_q.xy")


def test_convert_with_background(tmp_path):
    x, y, _, _ = synthetic()
    src = tmp_path / "s.xy"
    xrdconv.write(cu(x, y), src)
    p = xrdconv.convert(src, tmp_path / "s_net.xy", background={"method": "snip"})
    assert abs(np.median(p.y)) < 10
    out = xrdconv.convert_many([src], "xye", tmp_path / "out",
                               background={"points": BETWEEN, "order": 3},
                               x_axis="q", wavelength=1.5406)
    q = xrdconv.read(out[0])
    assert abs(np.median(q.y)) < 10 and q.x.max() < 6


def test_cli_background(tmp_path, capsys):
    x, y, _, _ = synthetic()
    src = tmp_path / "s.xy"
    xrdconv.write(cu(x, y), src)
    assert main(["convert", str(src), "-o", str(tmp_path / "a.xy"), "--bg", "auto", "--bg-save"]) == 0
    a = xrdconv.read(tmp_path / "a.xy")
    bg = xrdconv.read(tmp_path / "a_bg.xy")
    assert np.allclose(a.y + bg.y, y, atol=1e-3)

    assert main(["convert", str(src), "-o", str(tmp_path / "b.xy"), "--bg", "poly", "--bg-order", "5"]) == 0
    assert main(["convert", str(src), "-o", str(tmp_path / "c.xy"),
                 "--bg-points", ",".join(map(str, BETWEEN)), "--bg-order", "2"]) == 0
    assert main(["convert", str(src), "--to", "xye", "-o", str(tmp_path / "many"),
                 "--bg", "snip", "--bg-width", "1.5", "--bg-save", "--q", "--wavelength", "1.5406"]) == 0
    assert (tmp_path / "many" / "s.xye").exists() and (tmp_path / "many" / "s_bg.xye").exists()

    # bad combinations
    capsys.readouterr()
    assert main(["convert", str(src), "-o", str(tmp_path / "d.xy"), "--bg-order", "3"]) == 1
    assert main(["convert", str(src), "-o", str(tmp_path / "d.xy"), "--bg", "snip", "--bg-order", "3"]) == 1
    assert main(["convert", str(src), "-o", str(tmp_path / "d.xy"), "--bg", "poly", "--bg-points", "12,30"]) == 1
    assert main(["convert", str(src), "-o", str(tmp_path / "d.xy"), "--bg-points", "12,abc"]) == 1
    assert "error" in capsys.readouterr().err
