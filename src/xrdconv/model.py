"""Common in-memory data model shared by every reader and writer.

A :class:`Pattern` is one diffraction file. It holds one or more
:class:`Scan` objects (Bruker calls them *ranges*, Rigaku *groups*), the
X-ray wavelength and free-form metadata.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

# Standard characteristic wavelengths in angstrom (International Tables, vol. C).
ANODE_WAVELENGTHS: Dict[str, tuple] = {
    #        Ka1       Ka2       Kb
    "Cu": (1.540598, 1.544426, 1.392250),
    "Co": (1.788965, 1.792850, 1.620790),
    "Fe": (1.936042, 1.939980, 1.756610),
    "Cr": (2.289760, 2.293663, 2.084920),
    "Mo": (0.709319, 0.713609, 0.632305),
    "Ag": (0.559421, 0.563813, 0.497082),
    "W": (0.209010, 0.213828, 0.184374),
}

COUNTS = "counts"
CPS = "cps"


@dataclass
class Wavelength:
    """X-ray source description. Lengths are in angstrom."""

    anode: Optional[str] = None
    alpha1: Optional[float] = None
    alpha2: Optional[float] = None
    beta: Optional[float] = None
    ratio: Optional[float] = None  # I(Ka2) / I(Ka1)

    @classmethod
    def from_anode(cls, anode: str) -> "Wavelength":
        """Build the standard wavelengths for an anode symbol such as ``"Cu"``."""
        sym = normalize_anode(anode)
        if sym in ANODE_WAVELENGTHS:
            a1, a2, b = ANODE_WAVELENGTHS[sym]
            return cls(anode=sym, alpha1=a1, alpha2=a2, beta=b, ratio=0.5)
        return cls(anode=sym)

    @property
    def average(self) -> Optional[float]:
        """Weighted mean Ka wavelength, or ``alpha1`` when Ka2 is unknown."""
        if self.alpha1 is None:
            return None
        if self.alpha2 is None:
            return self.alpha1
        r = 0.5 if self.ratio is None else self.ratio
        return (self.alpha1 + r * self.alpha2) / (1.0 + r)

    def filled(self) -> "Wavelength":
        """Return a copy where missing values are taken from the anode tables."""
        w = copy.copy(self)
        if w.anode is None and w.alpha1 is not None:
            w.anode = guess_anode(w.alpha1)
        sym = normalize_anode(w.anode) if w.anode else None
        if sym in ANODE_WAVELENGTHS:
            a1, a2, b = ANODE_WAVELENGTHS[sym]
            w.alpha1 = a1 if w.alpha1 is None else w.alpha1
            w.alpha2 = a2 if w.alpha2 is None else w.alpha2
            w.beta = b if w.beta is None else w.beta
        if w.ratio is None and w.alpha2 is not None:
            w.ratio = 0.5
        return w


def normalize_anode(anode: Optional[str]) -> Optional[str]:
    if anode is None:
        return None
    s = anode.strip().strip("\x00").strip()
    if not s:
        return None
    return s[0].upper() + s[1:].lower()


def guess_anode(alpha1: float) -> Optional[str]:
    """Return the anode whose Ka1 line is within 0.01 A of ``alpha1``."""
    for sym, (a1, _a2, _b) in ANODE_WAVELENGTHS.items():
        if abs(a1 - alpha1) < 0.01:
            return sym
    return None


@dataclass
class Scan:
    """One continuous measurement range.

    Attributes:
        x: Scan axis positions, normally 2-theta in degrees.
        y: Intensities, in ``y_unit`` (``"counts"`` or ``"cps"``).
        sigma: Optional standard uncertainties of ``y``.
        step_time: Counting time per step in seconds, if known.
        x_label: Name of the scan axis (``"2Theta"`` by default).
        y_unit: ``"counts"`` or ``"cps"``.
        metadata: Free-form per-scan values read from the file.
    """

    x: np.ndarray
    y: np.ndarray
    sigma: Optional[np.ndarray] = None
    step_time: Optional[float] = None
    x_label: str = "2Theta"
    y_unit: str = COUNTS
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=float)
        self.y = np.asarray(self.y, dtype=float)
        if self.sigma is not None:
            self.sigma = np.asarray(self.sigma, dtype=float)
        if self.x.shape != self.y.shape:
            raise ValueError(
                f"x and y differ in length ({self.x.size} vs {self.y.size})"
            )
        if self.sigma is not None and self.sigma.shape != self.y.shape:
            raise ValueError("sigma and y differ in length")

    @classmethod
    def from_step(
        cls, start: float, step: float, y, **kwargs: Any
    ) -> "Scan":
        """Build a scan on an equidistant grid ``start + i*step``."""
        y = np.asarray(y, dtype=float)
        x = start + step * np.arange(y.size)
        return cls(x=x, y=y, **kwargs)

    def __len__(self) -> int:
        return int(self.x.size)

    @property
    def start(self) -> float:
        return float(self.x[0]) if self.x.size else float("nan")

    @property
    def stop(self) -> float:
        return float(self.x[-1]) if self.x.size else float("nan")

    @property
    def step(self) -> float:
        """Mean step size; exact for equidistant scans."""
        if self.x.size < 2:
            return 0.0
        return float((self.x[-1] - self.x[0]) / (self.x.size - 1))

    def is_equidistant(self, tol: float = 0.2) -> bool:
        """True when every x lies within ``tol`` steps of ``start + i*step``.

        Measuring against the ideal grid (not step by step) accepts angles that
        an export rounded to a few decimals, but rejects genuinely uneven scans.
        """
        if self.x.size < 3:
            return True
        s = self.step
        if s == 0:
            return False
        grid = self.x[0] + s * np.arange(self.x.size)
        # also allow exports that print 2-theta to 0.01 deg (deviation 0.005)
        limit = min(max(abs(s) * tol, 0.006), abs(s) * 0.45)
        return bool(np.max(np.abs(self.x - grid)) <= limit + 1e-9)

    def counts(self) -> np.ndarray:
        """Intensities as counts (needs ``step_time`` when stored as cps)."""
        if self.y_unit == COUNTS:
            return self.y.copy()
        if not self.step_time:
            raise ValueError("step_time is unknown: cannot convert cps to counts")
        return self.y * self.step_time

    def cps(self) -> np.ndarray:
        """Intensities as counts per second (needs ``step_time`` for counts)."""
        if self.y_unit == CPS:
            return self.y.copy()
        if not self.step_time:
            raise ValueError("step_time is unknown: cannot convert counts to cps")
        return self.y / self.step_time

    def as_counts(self) -> "Scan":
        """Copy of this scan with intensities in counts when possible."""
        s = copy.deepcopy(self)
        if s.y_unit == CPS and s.step_time:
            if s.sigma is not None:
                s.sigma = s.sigma * s.step_time
            s.y = s.y * s.step_time
            s.y_unit = COUNTS
        return s

    def as_cps(self) -> "Scan":
        """Copy of this scan with intensities in cps when possible."""
        s = copy.deepcopy(self)
        if s.y_unit == COUNTS and s.step_time:
            if s.sigma is not None:
                s.sigma = s.sigma / s.step_time
            s.y = s.y / s.step_time
            s.y_unit = CPS
        return s

    def esd(self) -> np.ndarray:
        """``sigma`` if present, else Poisson errors from the counts."""
        if self.sigma is not None:
            return self.sigma.copy()
        if self.y_unit == CPS and self.step_time:
            return np.sqrt(np.clip(self.y * self.step_time, 0, None)) / self.step_time
        return np.sqrt(np.clip(self.y, 0, None))


@dataclass
class Pattern:
    """A whole diffraction file: scans plus file-level information."""

    scans: List[Scan] = field(default_factory=list)
    wavelength: Wavelength = field(default_factory=Wavelength)
    sample: str = ""
    comment: str = ""
    date: str = ""
    source_format: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def single(
        cls,
        x,
        y,
        sigma=None,
        *,
        step_time: Optional[float] = None,
        y_unit: str = COUNTS,
        **kwargs: Any,
    ) -> "Pattern":
        """Convenience constructor for a one-scan pattern."""
        return cls(
            scans=[Scan(x=x, y=y, sigma=sigma, step_time=step_time, y_unit=y_unit)],
            **kwargs,
        )

    def __len__(self) -> int:
        return len(self.scans)

    def __iter__(self):
        return iter(self.scans)

    def __getitem__(self, i: int) -> Scan:
        return self.scans[i]

    @property
    def scan(self) -> Scan:
        """The first scan (most files hold only one)."""
        if not self.scans:
            raise ValueError("pattern holds no scans")
        return self.scans[0]

    @property
    def x(self) -> np.ndarray:
        return self.scan.x

    @property
    def y(self) -> np.ndarray:
        return self.scan.y

    def copy(self) -> "Pattern":
        return copy.deepcopy(self)

    def select(self, index: int) -> "Pattern":
        """A copy holding only scan ``index``."""
        p = copy.deepcopy(self)
        p.scans = [p.scans[index]]
        return p

    def merged(self) -> "Pattern":
        """A copy with all scans joined into one, sorted by x."""
        p = copy.deepcopy(self)
        if len(p.scans) <= 1:
            return p
        units = {s.y_unit for s in p.scans}
        scans = p.scans if len(units) == 1 else [s.as_cps() for s in p.scans]
        x = np.concatenate([s.x for s in scans])
        y = np.concatenate([s.y for s in scans])
        order = np.argsort(x, kind="stable")
        sig = None
        if all(s.sigma is not None for s in scans):
            sig = np.concatenate([s.sigma for s in scans])[order]
        st = {s.step_time for s in scans}
        p.scans = [
            Scan(
                x=x[order],
                y=y[order],
                sigma=sig,
                step_time=st.pop() if len(st) == 1 else None,
                y_unit=scans[0].y_unit,
                x_label=scans[0].x_label,
            )
        ]
        return p

    def summary(self) -> str:
        """Human-readable one-paragraph description."""
        lines = []
        if self.source_format:
            lines.append(f"format:     {self.source_format}")
        if self.sample:
            lines.append(f"sample:     {self.sample}")
        if self.date:
            lines.append(f"date:       {self.date}")
        w = self.wavelength
        if w.anode or w.alpha1:
            lines.append(
                f"wavelength: anode={w.anode} Ka1={w.alpha1} Ka2={w.alpha2} "
                f"ratio={w.ratio}"
            )
        for i, s in enumerate(self.scans):
            lines.append(
                f"scan {i}:     {len(s)} points, {s.x_label} {s.start:g} to "
                f"{s.stop:g} step {s.step:g}, y in {s.y_unit}"
                + (f", {s.step_time:g} s/step" if s.step_time else "")
            )
        return "\n".join(lines)
