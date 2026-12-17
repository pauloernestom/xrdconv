# xrdconv

Read, write and convert X-ray powder diffraction (XRD) data files in Python.
`xrdconv` is an open, cross-platform alternative to converters such as PowDLL:
every format has its own module, all of them share one data model, and a
command line tool covers batch conversion.

```bash
pip install xrdconv
```

## Quick start

```python
import xrdconv

pattern = xrdconv.read("sample.raw")      # format detected from the file content
print(pattern.summary())
x, y = pattern.x, pattern.y               # numpy arrays of the first scan

xrdconv.write(pattern, "sample.xrdml")    # format chosen from the extension
xrdconv.convert("sample.brml", "sample.xy")
xrdconv.convert_many(["a.raw", "b.raw"], "xrdml", out_dir="converted")
```

Each format can also be used on its own:

```python
from xrdconv.formats.bruker_raw import BrukerRawFormat

raw = BrukerRawFormat()
pattern = raw.read("sample.raw")
raw.write(pattern, "copy.raw")
```

Build a pattern from your own arrays:

```python
from xrdconv import Pattern, Wavelength

p = Pattern.single(x=two_theta, y=counts, step_time=1.0,
                   sample="Quartz", wavelength=Wavelength.from_anode("Cu"))
xrdconv.write(p, "quartz.raw")
```

## Command line

```bash
xrdconv formats                              # list formats
xrdconv info sample.raw                      # what is in a file
xrdconv convert sample.raw -o sample.xrdml   # one file
xrdconv convert *.raw --to xy -o out/        # many files into a folder
xrdconv convert multi.raw --to xy --scan -1  # merge all ranges into one XY
```

## Supported formats

| Name | Format | Extensions | Read | Write |
|---|---|---|:-:|:-:|
| `bruker_raw` | Bruker/Siemens DIFFRAC RAW v1, v2, v3, v4 (writes v3) | .raw | ✓ | ✓ |
| `bruker_brml` | Bruker DIFFRAC.SUITE BRML | .brml | ✓ | ✓ ¹ |
| `uxd` | Bruker/Siemens UXD | .uxd | ✓ | ✓ |
| `xrdml` | PANalytical XRDML (all schema versions; writes 1.5) | .xrdml | ✓ | ✓ |
| `philips_rd` | Philips PC-APD RD (V3/V5) | .rd | ✓ | ✓ |
| `philips_sd` | Philips PC-APD SD | .sd | ✓ | – |
| `philips_udf` | Philips UDF | .udf | ✓ | ✓ |
| `rigaku_ras` | Rigaku RAS | .ras | ✓ | ✓ |
| `rigaku_rasx` | Rigaku RASX | .rasx | ✓ | ✓ ¹ |
| `rigaku_asc` | Rigaku ASC | .asc | ✓ | ✓ |
| `gsas` | GSAS STD | .gsas .gs | ✓ | ✓ |
| `gsas_esd` | GSAS ESD | .gsa .esd | ✓ | ✓ |
| `fxye` | GSAS FXYE | .fxye | ✓ | ✓ |
| `cif` | Powder CIF | .cif | ✓ | ✓ |
| `mdi` | MDI Jade | .mdi | ✓ | ✓ |
| `cpi` | Sietronics CPI | .cpi | ✓ | ✓ |
| `riet7` | Riet7 / LHPM-Rietica DAT | .dat | ✓ | ✓ |
| `dbws` | DBWS | .dbw .rit .neu | ✓ | ✓ |
| `xdd` | XDD (Fourya, XFIT, Koalariet, TOPAS) | .xdd | ✓ | ✓ |
| `chi` | Fit2D CHI | .chi | ✓ | ✓ |
| `psi_dmc` | PSI DMC / HRPT neutron data | .dat | ✓ | – |
| `shimadzu_raw` | Shimadzu XRD binary (Ver 4.5) ² | .raw .org | ✓ | – |
| `plv` | XPowder PLV (legacy, Ver. 2.0, 3.0; writes 3.0) | .plv | ✓ | ✓ |
| `xlsx` | Excel workbook (one sheet per scan) | .xlsx | ✓ | ✓ |
| `nexus` | NeXus / HDF5, 1-D NXdata ³ | .nxs .h5 .hdf5 | ✓ | – |
| `xy` | Two-column text | .xy .txt | ✓ | ✓ |
| `xye` | Three-column text (Mercury XYE) | .xye | ✓ | ✓ |
| `csv` | Comma-separated | .csv | ✓ | ✓ |

¹ The writer makes a minimal archive that xrdconv and other readers open;
the vendor software may expect more elements.
² No public description exists: the layout was worked out from real files
and is checked for consistency on every read (files that do not add up are refused).
³ Needs h5py: `pip install "xrdconv[nexus]"`.

Any of these can also be read gzip-compressed (`scan.ras.gz`).

## 2θ to Q

Convert the scan axis from 2θ (degrees) to the momentum transfer
Q = 4π sin θ / λ (Å⁻¹). The file's own wavelength is used when it has one
(Kα1 for a lab source); otherwise, or to override it, give the wavelength in
Å or the X-ray energy in keV (λ = 12.398 / E):

```python
q = pattern.to_q()                  # wavelength stored in the file
q = pattern.to_q(0.7093)            # wavelength in angstrom
q = pattern.to_q(energy=17.48)      # energy in keV
xrdconv.write(q, "sample_q.xy", header=True)

xrdconv.convert("sample.ras", "sample_q.xye", x_axis="q", energy=30)
back = q.to_two_theta()             # and back
```

The helpers `two_theta_to_q`, `q_to_two_theta`, `energy_to_wavelength` and
`wavelength_to_energy` work on plain numbers and numpy arrays.

Q data can be written as XY, XYE, CSV, Fit2D CHI and Excel; formats that store
2θ angles (RAW, XRDML, GSAS...) refuse it rather than mislabel it.

```bash
xrdconv convert sample.raw -o sample_q.xy --q                  # file wavelength
xrdconv convert *.xy --to xye -o out/ --q --energy 17.48       # XY holds no wavelength
```

## Reader options

Some readers take options, passed through `read`:

```python
xrdconv.read("profile.cif", block="meas")            # pick a CIF data block
xrdconv.read("scan.ras", apply_attenuation=True)     # multiply Rigaku attenuator factors
xrdconv.read("book.xlsx", sheet="Sample 2")          # one sheet (default: every sheet with data)
```

Rigaku files keep the stored intensity column by default, because no
Rigaku document says whether it is already corrected; the factors are kept in
`scan.metadata["attenuation"]` and a warning is raised when they differ from 1.
XRDML attenuation factors are always applied.

## Data model

* `Pattern`: one file. Holds `scans`, `wavelength`, `sample`, `comment`,
  `date` and a free `metadata` dict.
* `Scan`: one range. Holds `x` (2-theta in degrees, or Q in Å⁻¹ when
  `x_label` is `"Q"`), `y`, optional `sigma`,
  `step_time` (seconds) and `y_unit` (`"counts"` or `"cps"`). Writers convert
  between counts and cps when the step time is known.
* `Wavelength`: anode, Kα1, Kα2, Kβ and the Kα2/Kα1 ratio.

## Adding a format

Subclass `xrdconv.FormatHandler`, implement `sniff`, `loads` and `dumps`,
then call `xrdconv.registry.register(MyFormat)`.

## Development

```bash
pip install -e ".[test]"
pytest                 # set XRDCONV_SAMPLES=/path/to/samples to run the real-file corpus
python -m build        # wheel and sdist in dist/
```

## License

MIT
