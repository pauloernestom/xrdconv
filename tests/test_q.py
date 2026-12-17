"""2-theta to Q conversion: Q = 4 pi sin(theta) / lambda."""

import io
import math

import numpy as np
import pytest

import xrdconv
from xrdconv import FormatError, Pattern, Scan, Wavelength, registry
from xrdconv.cli import main
from xrdconv.model import is_q_label, is_two_theta_label

CU_KA1 = 1.540598


def cu_pattern(**kw):
    x = np.linspace(10.0, 120.0, 551)
    y = 100 + 1000 * np.exp(-((x - 26.64) ** 2) / 0.01)
    return Pattern.single(x, y, step_time=1.0, sample="Quartz",
                          wavelength=Wavelength.from_anode("Cu"), **kw)


def test_energy_wavelength():
    assert xrdconv.energy_to_wavelength(12.398419843320026) == pytest.approx(1.0)
    assert xrdconv.energy_to_wavelength(8.04778) == pytest.approx(1.5406, abs=1e-4)  # Cu Ka1
    assert xrdconv.wavelength_to_energy(0.709319) == pytest.approx(17.4794, abs=1e-3)  # Mo Ka1
    with pytest.raises(ValueError):
        xrdconv.energy_to_wavelength(0)
    with pytest.raises(ValueError):
        xrdconv.wavelength_to_energy(-1)


def test_formula():
    # Q = 4 pi sin(theta) / lambda, checked against hand values
    q = xrdconv.two_theta_to_q([0.0, 60.0, 180.0], 1.0)
    assert q[0] == 0.0
    assert q[1] == pytest.approx(4 * math.pi * 0.5)       # sin 30 deg
    assert q[2] == pytest.approx(4 * math.pi)             # back-scattering
    # Quartz (101): d = 3.3435 A, so Q = 2 pi / d whatever the wavelength
    d = 3.3435
    for lam in (CU_KA1, 0.709319, 0.2):
        tth = 2 * math.degrees(math.asin(lam / (2 * d)))
        assert float(xrdconv.two_theta_to_q(tth, lam)) == pytest.approx(2 * math.pi / d)


def test_inverse():
    tth = np.linspace(1, 170, 50)
    back = xrdconv.q_to_two_theta(xrdconv.two_theta_to_q(tth, CU_KA1), CU_KA1)
    assert np.allclose(back, tth)
    with pytest.raises(ValueError, match="cannot be reached"):
        xrdconv.q_to_two_theta([9.0], CU_KA1)  # Q max for Cu is 8.16


def test_pattern_uses_file_wavelength():
    p = cu_pattern()
    q = p.to_q()
    assert q.scan.x_label == "Q"
    assert q.metadata["q_wavelength"] == CU_KA1  # Ka1, not the Ka average
    assert np.allclose(q.x, 4 * np.pi * np.sin(np.radians(p.x) / 2) / CU_KA1)
    assert np.array_equal(q.y, p.y)
    assert q.scan.step_time == 1.0
    # the original is untouched
    assert p.scan.x_label == "2Theta" and p.x[0] == 10.0


def test_anode_only_file():
    p = cu_pattern()
    p.wavelength = Wavelength(anode="Co")
    assert p.q_wavelength() == pytest.approx(1.788965)


def test_explicit_wavelength_or_energy_wins():
    p = cu_pattern()
    assert p.to_q(1.0).metadata["q_wavelength"] == 1.0
    w = p.to_q(energy=20.0).metadata["q_wavelength"]
    assert w == pytest.approx(12.398419843320026 / 20.0)
    with pytest.raises(ValueError, match="not both"):
        p.to_q(1.0, energy=20.0)
    with pytest.raises(ValueError):
        p.to_q(-1.0)


def test_no_wavelength_anywhere():
    p = Pattern.single([10, 20, 30], [1, 2, 3])
    with pytest.raises(ValueError, match="no wavelength"):
        p.to_q()
    assert p.to_q(energy=17.0).scan.x_label == "Q"


def test_round_trip_and_refuse_twice():
    p = cu_pattern()
    q = p.to_q(energy=30.0)
    with pytest.raises(ValueError, match="already Q"):
        q.to_q()
    back = q.to_two_theta()  # remembers the wavelength it used
    assert back.scan.x_label == "2Theta"
    assert np.allclose(back.x, p.x)


def test_non_two_theta_axis_refused():
    p = Pattern(scans=[Scan(x=[1, 2, 3], y=[1, 2, 3], x_label="Omega")],
                wavelength=Wavelength.from_anode("Cu"))
    with pytest.raises(ValueError, match="not 2-theta"):
        p.to_q()
    # coupled scans are 2-theta positions
    p.scans[0].x_label = "2Theta-Omega"
    assert p.to_q().scan.x_label == "Q"


def test_multi_scan_and_sigma():
    p = cu_pattern()
    p.scans.append(Scan(x=[130, 131], y=[5, 6], sigma=[1, 2]))
    q = p.to_q()
    assert all(s.x_label == "Q" for s in q.scans)
    assert np.array_equal(q.scans[1].sigma, [1, 2])
    assert q.merged().scan.x_label == "Q"


def test_labels():
    for lab in ("Q", "q", "Q (1/A)", "Q (Angstroms^-1)", "q_nm^-1"):
        assert is_q_label(lab), lab
    for lab in ("Quartz", "2Theta", "", None, "Omega"):
        assert not is_q_label(lab), lab
    assert is_two_theta_label("TwoTheta") and is_two_theta_label("2Theta-Omega")


Q_FORMATS = ["xy", "xye", "csv", "chi", "xlsx"]


@pytest.mark.parametrize("name", Q_FORMATS)
def test_q_written_and_read_back(name):
    q = cu_pattern().to_q()
    h = registry.get(name)
    opts = {"header": True} if name in ("xy", "xye") else {}
    back = h.loads(h.dumps(q, **opts), "f" + h.extensions[0])
    assert back.scan.x_label == "Q"
    assert np.allclose(back.x, q.x, rtol=1e-6)


def test_xy_header_names_wavelength():
    text = registry.get("xy").dumps(cu_pattern().to_q(), header=True).decode()
    assert "# Columns: Q counts" in text
    assert "# Wavelength: 1.5406" in text


@pytest.mark.parametrize("name", sorted(h.name for h in registry
                                        if h.can_write and h.name not in Q_FORMATS))
def test_two_theta_formats_refuse_q(name):
    q = cu_pattern().to_q()
    with pytest.raises(FormatError, match="stores 2-theta"):
        registry.get(name).dumps(q)


def test_convert_api(tmp_path):
    src = tmp_path / "a.xy"
    xrdconv.write(cu_pattern(), src, header=True)
    out = tmp_path / "a_q.xy"
    p = xrdconv.convert(src, out, x_axis="q", energy=8.04778, header=True)
    assert p.scan.x_label == "Q"
    assert xrdconv.read(out).scan.x_label == "Q"
    with pytest.raises(ValueError, match="x_axis"):
        xrdconv.convert(src, out, x_axis="d")
    written = xrdconv.convert_many([src], "xye", tmp_path / "out", x_axis="q", wavelength=1.0)
    assert xrdconv.read(written[0]).x[-1] == pytest.approx(4 * math.pi * math.sin(math.radians(60)))


def test_cli(tmp_path, capsys):
    src = tmp_path / "a.xy"
    xrdconv.write(cu_pattern(), src)
    out = tmp_path / "a.chi"
    assert main(["convert", str(src), "-o", str(out), "--q", "--energy", "8.04778"]) == 0
    assert xrdconv.read(out).scan.x_label == "Q"
    # an XY file holds no wavelength: --q alone fails cleanly
    assert main(["convert", str(src), "-o", str(tmp_path / "b.xy"), "--q"]) == 1
    assert "no wavelength" in capsys.readouterr().err
    assert main(["convert", str(src), "-o", str(tmp_path / "c.xy"), "--energy", "8"]) == 2
    assert main(["convert", str(src), "-o", str(tmp_path / "d.raw"), "--q", "--wavelength", "1.54"]) == 1
