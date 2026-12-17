"""NeXus / HDF5 powder data (``.nxs``, ``.h5``), read only.

Needs the optional ``h5py`` package (``pip install xrdconv[nexus]``).

The reader looks for a 1-D NXdata group: first the one named by the
``default`` attributes of the file and entry, then any NXdata. Its ``signal``
attribute names the intensity and ``axes`` the scan axis. Groups without those
attributes are accepted when they hold a ``two_theta``-like and an
``intensity``-like dataset of the same length (as the FAIRmat NXxrd_pan
``experiment_result`` group does). The wavelength is taken from an
NXsource with ``k_alpha_one`` / ``k_alpha_two`` / ``kbeta`` / ``xray_tube_material``.
"""

from __future__ import annotations

import io
from typing import List, Optional, Tuple

import numpy as np

from ..base import FormatError, FormatHandler, registry
from ..model import COUNTS, Pattern, Scan, Wavelength, normalize_anode

_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
_X_NAMES = ("two_theta", "2theta", "twotheta", "tth", "2th", "angle")
_Y_NAMES = ("intensity", "counts", "data", "i", "y")


def _attr(obj, key: str) -> Optional[str]:
    v = obj.attrs.get(key)
    if v is None:
        return None
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray):
        v = v.ravel()[0] if v.size else None
        if isinstance(v, bytes):
            return v.decode("utf-8", "replace")
    return None if v is None else str(v)


def _scalar(obj):
    try:
        v = obj[()]
    except Exception:
        return None
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray):
        if v.size != 1:
            return None
        v = v.ravel()[0]
        if isinstance(v, bytes):
            return v.decode("utf-8", "replace")
    return v.item() if hasattr(v, "item") else v


class NeXusFormat(FormatHandler):
    name = "nexus"
    description = "NeXus / HDF5 (1-D NXdata; needs h5py)"
    extensions = (".nxs", ".h5", ".hdf5", ".nx5")
    binary = True
    can_write = False

    def sniff(self, head: bytes, filename: str = "") -> float:
        return 0.9 if head.startswith(_HDF5_MAGIC) else 0.0

    def loads(self, data: bytes, filename: str = "", **options) -> Pattern:
        try:
            import h5py
        except ImportError:
            raise FormatError(
                "reading NeXus/HDF5 needs the h5py package: pip install 'xrdconv[nexus]'"
            ) from None
        try:
            f = h5py.File(io.BytesIO(data), "r")
        except OSError as e:
            raise FormatError(f"NeXus: not a readable HDF5 file ({e})") from None
        with f:
            found = self._find(f, h5py)
            if found is None:
                raise FormatError("NeXus: no 1-D NXdata with an intensity and a 2-theta axis")
            path, x, y, x_name = found
            p = Pattern(scans=[Scan(x=x, y=y, y_unit=COUNTS, x_label="2Theta" if self._is_tth(x_name) else x_name)])
            p.metadata["nxdata"] = path
            p.wavelength = self._wavelength(f, h5py)
            entry = path.strip("/").split("/")[0] if path.strip("/") else ""
            if entry and entry in f:
                for key in ("title", "sample/name", "experiment_config/count_time"):
                    if key in f[entry]:
                        v = _scalar(f[entry][key])
                        if key == "title" and isinstance(v, str):
                            p.comment = v
                        elif key == "sample/name" and isinstance(v, str):
                            p.sample = v
                        elif key.endswith("count_time") and isinstance(v, (int, float)):
                            p.scans[0].step_time = float(v)
        return p

    @staticmethod
    def _is_tth(name: str) -> bool:
        return name.lower() in ("two_theta", "2theta", "twotheta", "tth", "2th")

    def _find(self, f, h5py) -> Optional[Tuple[str, np.ndarray, np.ndarray, str]]:
        candidates: List[str] = []
        # the "default" chain first
        d = _attr(f, "default")
        if d and d in f:
            e = f[d]
            d2 = _attr(e, "default")
            if d2 and d2 in e:
                candidates.append(e[d2].name)
            candidates.append(e.name)
        groups: List[str] = []
        f.visititems(lambda n, o: groups.append("/" + n) if isinstance(o, h5py.Group) else None)
        nxdata = [g for g in groups if _attr(f[g], "NX_class") == "NXdata"]
        candidates += nxdata + [g for g in groups if g not in nxdata]
        seen = set()
        for g in candidates:
            if g in seen:
                continue
            seen.add(g)
            res = self._from_group(f[g], h5py)
            if res:
                return (g, *res)
        return None

    def _from_group(self, grp, h5py):
        def ds(name):
            o = grp.get(name)
            return o if isinstance(o, h5py.Dataset) and o.ndim == 1 and o.shape[0] > 1 else None

        sig = _attr(grp, "signal")
        axes = _attr(grp, "axes")
        if axes and axes.startswith("["):
            axes = axes.strip("[]").split(",")[0].strip(" '\"")
        y = ds(sig) if sig else None
        x = ds(axes) if axes else None
        x_name = axes or ""
        if y is None:
            y_name = next((n for n in grp if n.lower() in _Y_NAMES and ds(n) is not None), None)
            y = ds(y_name) if y_name else None
        if x is None:
            x_name = next((n for n in grp if n.lower() in _X_NAMES and ds(n) is not None), "")
            x = ds(x_name) if x_name else None
        if x is None or y is None or x.shape != y.shape:
            return None
        return np.asarray(x[()], dtype=float), np.asarray(y[()], dtype=float), x_name

    def _wavelength(self, f, h5py) -> Wavelength:
        src = []
        f.visititems(lambda n, o: src.append(o) if isinstance(o, h5py.Group) and _attr(o, "NX_class") == "NXsource" else None)
        for s in src:
            get = lambda k: _scalar(s[k]) if k in s else None  # noqa: E731
            a1 = get("k_alpha_one")
            if a1 is None:
                continue
            mat = get("xray_tube_material")
            return Wavelength(
                anode=normalize_anode(mat) if isinstance(mat, str) else None,
                alpha1=float(a1),
                alpha2=float(get("k_alpha_two")) if get("k_alpha_two") is not None else None,
                beta=float(get("kbeta")) if isinstance(get("kbeta"), (int, float)) else None,
                ratio=float(get("ratio_k_alphatwo_k_alphaone")) if get("ratio_k_alphatwo_k_alphaone") is not None else None,
            )
        return Wavelength()


registry.register(NeXusFormat)
