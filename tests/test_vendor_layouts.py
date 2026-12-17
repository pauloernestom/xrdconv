"""Readers on hand-built files laid out like the instruments write them."""

import io
import struct
import zipfile

import numpy as np
import pytest

import xrdconv


def test_bruker_raw_v1_two_ranges():
    def rng(n, start, step, following):
        h = bytearray(152)
        struct.pack_into("<I", h, 0, n)
        struct.pack_into("<f", h, 4, 2.0)
        struct.pack_into("<f", h, 8, step)
        struct.pack_into("<f", h, 20, start)
        struct.pack_into("<f", h, 24, -1e6)
        h[36:36 + 6] = b"SAMPLE"
        struct.pack_into("<f", h, 68, 1.5406)
        struct.pack_into("<f", h, 72, 1.5444)
        struct.pack_into("<I", h, 148, following)
        return bytes(h) + np.arange(n, dtype="<f4").tobytes()

    data = b"RAW " + rng(10, 5.0, 0.5, 1) + rng(5, 20.0, 1.0, 0)
    p = xrdconv.read(data)
    assert p.source_format == "bruker_raw" and p.metadata["raw_version"] == 1
    assert len(p.scans) == 2
    np.testing.assert_allclose(p.scans[0].x[:3], [5.0, 5.5, 6.0])
    np.testing.assert_allclose(p.scans[1].y, np.arange(5))
    assert p.sample == "SAMPLE" and p.scan.step_time == 2.0
    assert p.wavelength.anode == "Cu"


def test_bruker_raw_v2():
    head = bytearray(256)
    head[:4] = b"RAW2"
    struct.pack_into("<H", head, 4, 1)
    head[188:190] = b"Cu"
    struct.pack_into("<f", head, 190, 1.5406)
    rh = bytearray(48)
    struct.pack_into("<H", rh, 0, 48)
    struct.pack_into("<H", rh, 2, 4)
    struct.pack_into("<f", rh, 8, 1.0)
    struct.pack_into("<f", rh, 12, 0.05)
    struct.pack_into("<f", rh, 16, 10.0)
    data = bytes(head) + bytes(rh) + np.array([1, 2, 3, 4], "<f4").tobytes()
    p = xrdconv.read(data)
    assert p.metadata["raw_version"] == 2
    np.testing.assert_allclose(p.x, [10, 10.05, 10.1, 10.15], atol=1e-5)
    np.testing.assert_allclose(p.y, [1, 2, 3, 4])


def test_bruker_raw_v3_supplementary_header():
    h = xrdconv.registry.get("bruker_raw")
    p = xrdconv.Pattern.single(x=np.linspace(5, 6, 11), y=np.arange(11.0), step_time=1)
    data = bytearray(h.dumps(p))
    # insert a 40-byte supplementary header after the range header
    off = 712 + 304
    struct.pack_into("<I", data, 712 + 256, 40)
    data[off:off] = b"\x00" * 40
    q = h.loads(bytes(data))
    np.testing.assert_allclose(q.y, np.arange(11.0))


def test_bruker_raw_v4():
    n = 6
    head = bytearray(61)
    head[:7] = b"RAW4.00"
    head[12:22] = b"2024-01-02"
    # type 10 key/value segment
    key, val = b"SampleID".ljust(24, b"\0"), b"Corundum\0\0\0\0"
    seg10 = struct.pack("<II", 10, 8 + 4 + 24 + len(val)) + b"\0" * 4 + key + val
    # type 30 X-ray source segment (120 bytes)
    seg30 = bytearray(120)
    struct.pack_into("<II", seg30, 0, 30, 120)
    struct.pack_into("<5d", seg30, 72, 1.5418, 1.5406, 1.5444, 1.3922, 0.5)
    seg30[72 + 44:72 + 48] = b"Cu\0\0"
    # range: 160-byte header + 0-byte sub-header
    rng = bytearray(160)
    struct.pack_into("<I", rng, 0, 0)
    rng[32:32 + 14] = b"Locked Coupled"
    struct.pack_into("<d", rng, 72, 20.0)
    struct.pack_into("<d", rng, 80, 0.1)
    struct.pack_into("<I", rng, 88, n)
    struct.pack_into("<f", rng, 92, 0.5)
    struct.pack_into("<I", rng, 136, 4)
    struct.pack_into("<I", rng, 140, 0)
    data = bytes(head) + seg10 + bytes(seg30) + bytes(rng) + np.arange(n, dtype="<f4").tobytes()
    p = xrdconv.read(data)
    assert p.metadata["raw_version"] == 4
    assert p.sample == "Corundum"
    assert p.wavelength.alpha1 == pytest.approx(1.5406)
    assert p.wavelength.anode == "Cu"
    np.testing.assert_allclose(p.x, 20 + 0.1 * np.arange(n))
    np.testing.assert_allclose(p.y, np.arange(n))


def test_xrdml_v2_listpositions_cps():
    doc = b"""<?xml version="1.0" encoding="UTF-8"?>
<xrdMeasurements xmlns="http://www.xrdml.com/XRDMeasurement/2.0" status="Completed">
 <sample type="To be analyzed"><id>S1</id><name>Silicon</name></sample>
 <xrdMeasurement measurementType="Scan" status="Completed">
  <usedWavelength intended="K-Alpha 1"><kAlpha1 unit="Angstrom">1.5405980</kAlpha1>
   <kAlpha2 unit="Angstrom">1.5444260</kAlpha2><ratioKAlpha2KAlpha1>0.5</ratioKAlpha2KAlpha1></usedWavelength>
  <incidentBeamPath><xRayTube><tension unit="kV">45</tension><current unit="mA">40</current>
   <anodeMaterial>Cu</anodeMaterial></xRayTube></incidentBeamPath>
  <scan appendNumber="0" mode="Continuous" scanAxis="Gonio" status="Completed">
   <dataPoints>
    <positions axis="2Theta" unit="deg"><listPositions>10 10.5 11.5</listPositions></positions>
    <positions axis="Omega" unit="deg"><startPosition>5</startPosition><endPosition>5.75</endPosition></positions>
    <commonCountingTime unit="seconds">2</commonCountingTime>
    <beamAttenuationFactors>1 10 1</beamAttenuationFactors>
    <counts unit="cps">5 6 7</counts>
   </dataPoints>
  </scan>
 </xrdMeasurement>
</xrdMeasurements>"""
    p = xrdconv.read(doc)
    assert p.source_format == "xrdml" and p.sample == "Silicon"
    np.testing.assert_allclose(p.x, [10, 10.5, 11.5])
    np.testing.assert_allclose(p.y, [5, 60, 7])
    assert p.scan.y_unit == "cps"
    np.testing.assert_allclose(p.scan.counts(), [10, 120, 14])


def test_ras_attenuation_shift_jis():
    text = (
        "*RAS_DATA_START\r\n*RAS_HEADER_START\r\n"
        '*FILE_SAMPLE "試料A"\r\n*HW_XG_TARGET_NAME "Cu"\r\n'
        '*HW_XG_WAVE_LENGTH_ALPHA1 "1.540593"\r\n*MEAS_SCAN_START "10.0000"\r\n'
        '*MEAS_SCAN_STEP "0.0200"\r\n*MEAS_SCAN_SPEED "1.2000"\r\n'
        '*MEAS_SCAN_SPEED_UNIT "deg/min"\r\n*RAS_HEADER_END\r\n*RAS_INT_START\r\n'
        "10.0000 100 1.0000\r\n10.0200 200 2.5000\r\n10.0400 300 1.0000\r\n"
        "*RAS_INT_END\r\n*RAS_DATA_END\r\n"
    ).encode("cp932")
    with pytest.warns(UserWarning, match="attenuator"):
        p = xrdconv.read(text)
    assert p.source_format == "rigaku_ras" and p.sample == "試料A"
    np.testing.assert_allclose(p.y, [100, 200, 300])  # stored values by default
    np.testing.assert_allclose(p.scan.metadata["attenuation"], [1, 2.5, 1])
    p = xrdconv.read(text, apply_attenuation=True)
    np.testing.assert_allclose(p.y, [100, 500, 300])
    assert p.scan.step_time == pytest.approx(1.0)


def test_rasx_archive():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("Data0/Profile0.txt", "5.00\t10\t1\r\n5.01\t20\t1\r\n5.02\t30\t2\r\n")
        zf.writestr("Data0/MesurementConditions0.xml",
                    "<MeasurementConditions><GeneralInformation><SampleName>Al2O3</SampleName>"
                    "</GeneralInformation><HWConfigurations><XrayGenerator><TargetName>Cu</TargetName>"
                    "<WavelengthKalpha1>1.540593</WavelengthKalpha1></XrayGenerator></HWConfigurations>"
                    "<ScanInformation><Step>0.01</Step><Speed>0.6</Speed><SpeedUnit>deg/min</SpeedUnit>"
                    "</ScanInformation></MeasurementConditions>")
    p = xrdconv.read(buf.getvalue(), apply_attenuation=True)
    assert p.source_format == "rigaku_rasx" and p.sample == "Al2O3"
    np.testing.assert_allclose(p.y, [10, 20, 60])
    assert p.scan.step_time == pytest.approx(1.0)


def test_brml_dataviews():
    raw = """<RawData><DataRoutes><DataRoute RouteFlag="Final">
      <ScanInformation><TimePerStep>0.5</TimePerStep></ScanInformation>
      <DataViews>
        <RawDataView Start="0" Length="1"><Recording LogicName="MeasuredTime"/></RawDataView>
        <RawDataView Start="1" Length="1"><Recording LogicName="TwoTheta"/></RawDataView>
        <RawDataView Start="2" Length="1"><Recording LogicName="Counter1D"/></RawDataView>
      </DataViews>
      <Datum>0.5,20.00,11</Datum><Datum>0.5,20.02,12</Datum><Datum>0.5,20.04,13</Datum>
    </DataRoute></DataRoutes>
    <FixedInformation><Instrument><WaveLengthAlpha1 Value="1.5406"/></Instrument></FixedInformation>
    </RawData>"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("Experiment0/RawData0.xml", raw)
    p = xrdconv.read(buf.getvalue(), format="bruker_brml")
    np.testing.assert_allclose(p.x, [20, 20.02, 20.04])
    np.testing.assert_allclose(p.y, [11, 12, 13])
    assert p.scan.step_time == 0.5 and p.wavelength.alpha1 == 1.5406


def test_brml_default_columns():
    raw = ("<RawData><DataRoutes><DataRoute>"
           "<Datum>1,1,10.0,5.0,7</Datum><Datum>1,1,10.1,5.05,8</Datum>"
           "</DataRoute></DataRoutes></RawData>")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("Experiment0/RawData0.xml", raw)
    p = xrdconv.read(buf.getvalue(), format="bruker_brml")
    np.testing.assert_allclose(p.x, [10, 10.1])
    np.testing.assert_allclose(p.y, [7, 8])


def test_uxd_two_column_and_peaklist():
    text = b"""; comment
_FILEVERSION=1
_SAMPLE='abc'
_WL1=1.54056
; range 1
_DRIVE='COUPLED'
_STEPTIME=2
_2THETACOUNTS
  10.0   5
  10.1   6
_2THETA-I
  10.05  100
"""
    p = xrdconv.read(text)
    assert p.source_format == "uxd" and p.sample == "abc"
    np.testing.assert_allclose(p.x, [10.0, 10.1])
    np.testing.assert_allclose(p.y, [5, 6])


def test_udf_sample():
    text = b"""SampleIdent,Sample5 ,/
Title1,Dat2rit program ,/
Title2,Sample5 ,/
DataAngleRange,   5.0000, 120.0000,/
ScanStepSize,    0.020,/
RawScan
     6234,     6185,     5969,     6129,     6199,     5988,     6046,     5922
     5996,     5726,     5719,     5871,     5926,     5869,     5847,     5763
     442/
"""
    p = xrdconv.read(text)
    assert p.source_format == "philips_udf"
    assert len(p.scan) == 17 and p.y[-1] == 442
    assert p.x[1] == pytest.approx(5.02)


def test_rigaku_asc_two_groups():
    text = b"""*TYPE           =  Raw
*GROUP_COUNT    =  2
*BEGIN
*START          =  10.0
*STOP           =  10.3
*STEP           =  0.1
*COUNT          =  4
1, 2, 3, 4
*END
*BEGIN
*START          =  20.0
*STEP           =  0.5
*COUNT          =  2
7, 8
*END
*EOF
"""
    p = xrdconv.read(text)
    assert p.source_format == "rigaku_asc" and len(p.scans) == 2
    np.testing.assert_allclose(p.scans[1].x, [20, 20.5])


def test_philips_rd_v5():
    head = bytearray(810)
    head[:4] = b"V5RD"
    head[85] = 0  # Cu
    struct.pack_into("<3d", head, 214, 0.05, 10.0, 10.15)
    vals = np.array([100, 200, 300, 400], "<u2")  # counts = p^2/100
    p = xrdconv.read(bytes(head) + vals.tobytes())
    np.testing.assert_allclose(p.y, [100, 400, 900, 1600])
    np.testing.assert_allclose(p.x, [10, 10.05, 10.1, 10.15])
    assert p.wavelength.anode == "Cu"


def test_pdcif_su():
    text = b"""data_test
_pd_spec_id 'quartz'
_diffrn_radiation_wavelength 1.5406
loop_
_pd_meas_2theta_scan
_pd_meas_counts_total
10.00 100(10)
10.02 121(11)
"""
    p = xrdconv.read(text)
    assert p.source_format == "cif" and p.sample == "quartz"
    np.testing.assert_allclose(p.y, [100, 121])
    np.testing.assert_allclose(p.scan.sigma, [10, 11])


def test_xy_with_header_and_comma():
    text = b"# my scan\nAngle,Intensity\n10.0,5\n10.1,6\n10.2,7\n10.3,8\n"
    p = xrdconv.read(text, format="xy")
    np.testing.assert_allclose(p.y, [5, 6, 7, 8])


def test_unknown_raises():
    with pytest.raises(xrdconv.FormatError):
        xrdconv.read(b"\x01\x02\x03 nothing useful here")


def test_xrdml_v1_intensities_not_reattenuated():
    doc = b"""<xrdMeasurements xmlns="http://www.xrdml.com/XRDMeasurement/1.5">
 <xrdMeasurement measurementType="Scan"><scan><dataPoints>
  <positions axis="2Theta" unit="deg"><startPosition>10</startPosition><endPosition>11</endPosition></positions>
  <beamAttenuationFactors>1 10 1</beamAttenuationFactors>
  <intensities unit="counts">5 60 7</intensities>
 </dataPoints></scan></xrdMeasurement></xrdMeasurements>"""
    np.testing.assert_allclose(xrdconv.read(doc).y, [5, 60, 7])


def test_bruker_raw_v3_measured_two_theta_records():
    h = xrdconv.registry.get("bruker_raw")
    p = xrdconv.Pattern.single(x=[5.0, 5.1, 5.2], y=[1.0, 2.0, 3.0], step_time=1)
    data = bytearray(h.dumps(p))
    rng = 712
    struct.pack_into("<I", data, rng + 248, 1)   # measured 2-theta follows each value
    struct.pack_into("<I", data, rng + 252, 12)  # 4-byte intensity + 8-byte angle
    body = b"".join(struct.pack("<fd", y, x) for x, y in ((5.0, 1), (5.11, 2), (5.19, 3)))
    data = bytes(data[: rng + 304]) + body
    q = h.loads(data)
    np.testing.assert_allclose(q.x, [5.0, 5.11, 5.19])
    np.testing.assert_allclose(q.y, [1, 2, 3])
