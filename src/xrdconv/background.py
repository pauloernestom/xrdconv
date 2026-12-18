"""Background estimation and subtraction for powder patterns.

Two ways to get a background, both numpy only (so they also run in Pyodide):

* :func:`fit_background_points`: a polynomial of a chosen order through
  anchor points that you pick between the peaks (each anchor takes the local
  intensity of the pattern, so a click near the baseline is enough).
* :func:`auto_background`: no input needed. ``method="snip"`` (default) is the
  SNIP peak-clipping algorithm; ``method="poly"`` is an iterative polynomial
  fit that drops the points above the curve until only the baseline is left.

:func:`remove_background` applies either one to every scan of a
:class:`~xrdconv.model.Pattern` and returns the background-free pattern plus
the background itself as a pattern, so both can be written to any format.

Example::

    net, bg = xrdconv.remove_background(pattern)                  # SNIP
    net, bg = xrdconv.remove_background(pattern, method="poly", order=5)
    net, bg = xrdconv.remove_background(pattern, points=[12, 20, 35, 52, 70], order=3)
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.polynomial import Polynomial

from .model import Pattern

__all__ = [
    "anchor_points",
    "auto_background",
    "fit_background_points",
    "poly_background",
    "remove_background",
    "snip_background",
    "subtract_background",
]

#: Methods accepted by :func:`auto_background`.
AUTO_METHODS = ("snip", "poly")


# ---- helpers ---------------------------------------------------------------

def _xy(x, y) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be 1-D arrays of the same length")
    return x, y


def _step(x: np.ndarray) -> float:
    """Mean absolute step of the scan axis."""
    if x.size < 2:
        return 1.0
    s = abs(float(x[-1] - x[0])) / (x.size - 1)
    return s if s > 0 else 1.0


def _smooth(y: np.ndarray, points: int) -> np.ndarray:
    """Moving average over ``points`` (odd) samples, edges padded with the end values."""
    points = int(points)
    if points < 2 or y.size < 3:
        return y.copy()
    if points % 2 == 0:
        points += 1
    points = min(points, y.size if y.size % 2 else y.size - 1)
    h = points // 2
    padded = np.pad(y, h, mode="edge")
    return np.convolve(padded, np.ones(points) / points, mode="valid")


# ---- SNIP --------------------------------------------------------------------

def _lls(v: np.ndarray) -> np.ndarray:
    return np.log(np.log(np.sqrt(v + 1.0) + 1.0) + 1.0)


def _lls_inv(v: np.ndarray) -> np.ndarray:
    return (np.exp(np.exp(v) - 1.0) - 1.0) ** 2 - 1.0


def snip_background(x, y, width: Optional[float] = None, *, iterations: Optional[int] = None,
                    lls: bool = True, smooth: Optional[int] = None, decreasing: bool = True,
                    offset: bool = True) -> np.ndarray:
    """SNIP background (Ryan et al. 1988; Morhac et al. 1997).

    Each pass replaces a point by the mean of its neighbours ``p`` points away
    when that mean is lower, which clips peaks narrower than the window while
    keeping slowly varying background.

    Args:
        x, y: the scan.
        width: the widest feature, in units of ``x`` (degrees 2-theta, or
            1/angstrom for Q), that is treated as a peak and clipped; broader
            humps stay in the background. Default: 1/30 of the scan range
            (about 2 degrees on a 10-70 degree scan).
        iterations: the window half-width in points; overrides ``width``.
        lls: work on log(log(sqrt(y))) to treat weak and strong peaks alike.
        smooth: moving-average points applied first, so the background does
            not follow the noise minima. Default: a quarter of the window
            half-width (0 or 1 to switch off).
        decreasing: shrink the window from large to small (gives smoother
            backgrounds under peak tails).
        offset: clipping leaves the curve at the bottom of the noise; lift
            it so the noise of the baseline is centred on it (see
            :func:`_noise_offset`).

    Returns:
        The background on ``x``.
    """
    x, y = _xy(x, y)
    n = y.size
    if n < 3:
        return y.copy()
    if iterations is None:
        if width is None:
            width = abs(float(x[-1] - x[0])) / 30.0
        if not width > 0:
            raise ValueError(f"width must be positive, got {width!r}")
        iterations = int(round(width / _step(x) / 2.0))
    iterations = max(1, min(int(iterations), n))

    if smooth is None:
        smooth = max(3, iterations // 4)
    ys = _smooth(y, smooth) if smooth > 1 else y.copy()
    v = ys.copy()
    shift = float(np.nanmin(v))
    v = v - shift
    if lls:
        v = _lls(v)
    # pad with the end values so the window also works near both ends
    v = np.pad(v, iterations, mode="edge")
    passes = range(iterations, 0, -1) if decreasing else range(1, iterations + 1)
    for p in passes:
        mid = 0.5 * (v[:-2 * p] + v[2 * p:])
        np.minimum(v[p:-p], mid, out=v[p:-p])
    v = v[iterations:-iterations]
    if lls:
        v = _lls_inv(v)
    bg = np.minimum(v + shift, ys)
    if offset:
        bg = bg + _noise_offset(y - bg)
    return bg


def _noise_offset(r: np.ndarray, k: float = 2.0) -> float:
    """Mean of the baseline residuals ``r = y - background``.

    The noise level comes from the point-to-point differences (robust to
    peaks); points more than ``k`` noise levels above the current offset are
    peaks and left out. Iterated to convergence.
    """
    if r.size < 3:
        return 0.0
    d = np.diff(r)
    s = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2.0)
    if not s > 0:
        return 0.0
    c = 0.0
    for _ in range(50):
        m = r < c + k * s
        if not m.any():
            break
        c_new = float(r[m].mean())
        if abs(c_new - c) < 1e-6 * s:
            c = c_new
            break
        c = c_new
    return max(c, 0.0)


# ---- iterative polynomial -------------------------------------------------------

def poly_background(x, y, order: int = 4, *, max_iter: int = 200, tol: float = 1e-3,
                    smooth: int = 0) -> np.ndarray:
    """Iterative polynomial background (I-ModPoly, Zhao et al. 2007).

    A polynomial of ``order`` is fitted; points that lie more than one
    residual standard deviation above it are pulled down onto the curve and
    the fit repeats until it stops changing. Peaks drop out, the baseline and
    its noise stay.

    Args:
        x, y: the scan.
        order: polynomial order (clamped to the number of points - 1).
        max_iter: maximum number of fits.
        tol: stop when the residual deviation changes by less than this fraction.
        smooth: optional moving-average points applied first.

    Returns:
        The background on ``x``.
    """
    x, y = _xy(x, y)
    order = int(order)
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}")
    if y.size == 0:
        return y.copy()
    order = min(order, y.size - 1)
    work = _smooth(y, smooth) if smooth and smooth > 1 else y.copy()
    fit = Polynomial.fit(x, work, order)
    b = fit(x)
    dev = float(np.std(work - b))
    # first pass: drop the points that are clearly peaks
    keep = work <= b + dev
    if keep.sum() > order + 1:
        xk, wk = x[keep], work[keep]
    else:
        xk, wk = x, work
    for _ in range(max_iter):
        fit = Polynomial.fit(xk, wk, order)
        bk = fit(xk)
        new_dev = float(np.std(wk - bk))
        wk = np.minimum(wk, bk + new_dev)
        if dev == 0 or abs(new_dev - dev) <= tol * abs(dev):
            break
        dev = new_dev
    return fit(x)


def auto_background(x, y, method: str = "snip", **options: Any) -> np.ndarray:
    """Automatic background with no anchor points.

    ``method="snip"`` (default) calls :func:`snip_background` (options
    ``width``, ``iterations``, ``lls``, ``smooth``); ``method="poly"`` calls
    :func:`poly_background` (options ``order``, ``max_iter``, ``tol``).
    """
    m = (method or "snip").lower()
    if m == "snip":
        return snip_background(x, y, **options)
    if m in ("poly", "polynomial", "imodpoly"):
        return poly_background(x, y, **options)
    raise ValueError(f"unknown background method {method!r} (use 'snip' or 'poly')")


# ---- anchor points -----------------------------------------------------------

def anchor_points(x, y, points, *, window: Optional[float] = None,
                  snap: str = "median") -> np.ndarray:
    """Turn picked positions into (x, y) anchor points, sorted by x.

    ``points`` holds x positions, (x, y) pairs, or a mix. A bare x takes the
    local intensity of the pattern: the ``snap`` statistic (``"median"``,
    ``"min"`` or ``"mean"``) of ``y`` within ``window`` (in x units, default
    10 steps) around it, so that one noisy point does not decide the curve.
    Pairs are used as given. Positions outside the scan are refused;
    duplicate x keep the first one.
    """
    x, y = _xy(x, y)
    if x.size == 0:
        raise ValueError("the scan is empty")
    lo, hi = float(np.min(x)), float(np.max(x))
    step = _step(x)
    half = (10 * step if window is None else float(window)) / 2.0
    stat = {"median": np.median, "min": np.min, "mean": np.mean}.get(snap)
    if stat is None:
        raise ValueError(f"snap must be 'median', 'min' or 'mean', not {snap!r}")
    out = []
    for pt in points:
        if np.ndim(pt) == 0:
            px, py = float(pt), None
        else:
            if len(pt) != 2:
                raise ValueError(f"an anchor point is x or (x, y), not {pt!r}")
            px, py = float(pt[0]), (None if pt[1] is None else float(pt[1]))
        if not (lo - step <= px <= hi + step):
            raise ValueError(f"point {px:g} is outside the scan ({lo:g} to {hi:g})")
        if py is None:
            near = np.abs(x - px) <= max(half, step / 2)
            if not near.any():
                near = np.abs(x - px) == np.min(np.abs(x - px))
            py = float(stat(y[near]))
        out.append((px, py))
    if not out:
        return np.empty((0, 2))
    arr = np.array(out, dtype=float)
    arr = arr[np.argsort(arr[:, 0], kind="stable")]
    _, first = np.unique(arr[:, 0], return_index=True)
    return arr[np.sort(first)]


def fit_background_points(x, y, points, order: int = 3, *, window: Optional[float] = None,
                          snap: str = "median") -> np.ndarray:
    """Polynomial background through picked anchor points.

    Args:
        x, y: the scan.
        points: x positions between the peaks, or explicit (x, y) pairs (see
            :func:`anchor_points`).
        order: polynomial order; lowered to (number of points - 1) when there
            are too few points (2 points give a line, 1 a constant).
        window, snap: how a bare x position takes its intensity.

    Returns:
        The background on ``x`` (least squares fit when there are more points
        than ``order + 1``, exact interpolation otherwise).
    """
    x, y = _xy(x, y)
    anchors = anchor_points(x, y, points, window=window, snap=snap)
    if len(anchors) == 0:
        raise ValueError("no background points given")
    order = int(order)
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}")
    order = min(order, len(anchors) - 1)
    if len(anchors) == 1:
        return np.full_like(x, anchors[0, 1])
    poly = Polynomial.fit(anchors[:, 0], anchors[:, 1], order)
    return poly(x)


# ---- patterns ----------------------------------------------------------------------

def subtract_background(pattern: Pattern, background, *, info: Optional[Dict[str, Any]] = None,
                        clip: bool = False) -> Pattern:
    """Copy of ``pattern`` with ``background`` subtracted from every scan.

    ``background`` is an array (one-scan patterns), a list of arrays (one per
    scan) or a :class:`Pattern` with the same scans. Each scan keeps the
    uncertainties of the measured data in ``sigma`` (the background is smooth,
    so the counting noise does not change), which keeps XYE/GSAS ESD output
    right. ``clip=True`` sets negative net intensities to 0. ``info`` is stored
    in ``metadata["background"]`` of the pattern.
    """
    if isinstance(background, Pattern):
        bgs = [s.y for s in background.scans]
    elif isinstance(background, (list, tuple)) and len(background) and np.ndim(background[0]) == 1:
        bgs = list(background)
    else:
        bgs = [background]
    if len(bgs) != len(pattern.scans):
        raise ValueError(f"{len(bgs)} background curves for {len(pattern.scans)} scans")
    p = copy.deepcopy(pattern)
    for scan, bg in zip(p.scans, bgs):
        bg = np.asarray(bg, dtype=float)
        if bg.shape != scan.y.shape:
            raise ValueError(f"background has {bg.size} points, the scan {scan.y.size}")
        if scan.sigma is None:
            scan.sigma = scan.esd()
        scan.y = scan.y - bg
        if clip:
            scan.y = np.clip(scan.y, 0, None)
    p.metadata["background"] = dict(info) if info else {"subtracted": True}
    return p


def _scan_background(x, y, points, order, method, options) -> Tuple[np.ndarray, np.ndarray]:
    """Background and anchor points for one scan."""
    if points is not None:
        lo, hi = float(np.min(x)), float(np.max(x))
        step = _step(x)
        mine = [pt for pt in points
                if lo - step <= (float(pt) if np.ndim(pt) == 0 else float(pt[0])) <= hi + step]
        if not mine:
            raise ValueError(f"no background points within the scan ({lo:g} to {hi:g})")
        opts = {k: v for k, v in options.items() if k in ("window", "snap")}
        anchors = anchor_points(x, y, mine, **opts)
        bg = fit_background_points(x, y, anchors, 3 if order is None else order)
        return bg, anchors
    if order is not None and (method or "snip").lower() != "snip":
        options = {**options, "order": order}
    return auto_background(x, y, method, **options), np.empty((0, 2))


def remove_background(pattern: Pattern, *, points: Optional[Sequence] = None,
                      order: Optional[int] = None, method: str = "snip",
                      clip: bool = False, **options: Any) -> Tuple[Pattern, Pattern]:
    """Estimate and subtract the background of every scan.

    With ``points`` (x positions or (x, y) pairs in the scan's own axis) a
    polynomial of ``order`` (default 3) is fitted through them; each scan uses
    the points inside its range. Without points the background is automatic:
    ``method`` is ``"snip"`` (default, option ``width``) or ``"poly"``
    (``order``, default 4). Other options go to the chosen function.

    Returns:
        ``(net, background)``: the subtracted pattern and the background as a
        pattern on the same axis, both ready to write. ``net.metadata
        ["background"]`` records how it was made.
    """
    bg_pattern = copy.deepcopy(pattern)
    curves: List[np.ndarray] = []
    anchors_all: List[List[List[float]]] = []
    for scan, bscan in zip(pattern.scans, bg_pattern.scans):
        bg, anchors = _scan_background(scan.x, scan.y, points, order, method, dict(options))
        curves.append(bg)
        anchors_all.append(anchors.tolist())
        bscan.y = bg
        bscan.sigma = None
    if points is not None:
        info: Dict[str, Any] = {"method": "points", "order": 3 if order is None else int(order),
                                "points": anchors_all if len(anchors_all) > 1 else anchors_all[0]}
    else:
        info = {"method": (method or "snip").lower()}
        if order is not None:
            info["order"] = int(order)
        info.update({k: v for k, v in options.items() if isinstance(v, (int, float, str, bool))})
    net = subtract_background(pattern, curves, info=info, clip=clip)
    bg_pattern.metadata["background"] = dict(info, curve=True)
    if bg_pattern.sample:
        bg_pattern.sample = f"{bg_pattern.sample} (background)"
    return net, bg_pattern
