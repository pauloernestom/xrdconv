"""Common in-memory data model shared by every reader and writer.

A :class:`Pattern` is one diffraction file. It holds one or more
:class:`Scan` objects (Bruker calls them *ranges*, Rigaku *groups*), the
X-ray wavelength and free-form metadata.
"""

from __future__ import annotations

import copy
import re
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

#: Scan axis labels: 2-theta in degrees, or momentum transfer Q in 1/angstrom.
TWO_THETA = "2Theta"
Q = "Q"

#: h*c in keV*angstrom (CODATA 2018), so that lambda[A] = HC_KEV_A / E[keV].
HC_KEV_A = 12.398419843320026


def energy_to_wavelength(energy_kev: float) -> float:
    """X-ray wavelength in angstrom for a photon energy in keV."""
    e = float(energy_kev)
    if not e > 0:
        raise ValueError(f"energy must be positive, got {energy_kev!r} keV")
    return HC_KEV_A / e


def wavelength_to_energy(wavelength: float) -> float:
    """Photon energy in keV for an X-ray wavelength in angstrom."""
    w = float(wavelength)
    if not w > 0:
        raise ValueError(f"wavelength must be positive, got {wavelength!r} A")
    return HC_KEV_A / w


def two_theta_to_q(two_theta, wavelength: float) -> np.ndarray:
    """Momentum transfer ``Q = 4 pi sin(theta) / lambda`` in 1/angstrom.

    ``two_theta`` is in degrees, ``wavelength`` in angstrom.
    """
    w = float(wavelength)
    if not w > 0:
        raise ValueError(f"wavelength must be positive, got {wavelength!r} A")
    tth = np.asarray(two_theta, dtype=float)
    return 4.0 * np.pi * np.sin(np.radians(tth) / 2.0) / w


def q_to_two_theta(q, wavelength: float) -> np.ndarray:
    """2-theta in degrees for ``q`` in 1/angstrom (inverse of :func:`two_theta_to_q`).

    Raises ``ValueError`` when a ``q`` is beyond ``4 pi / lambda`` (no reflection
    is possible at that wavelength).
    """
    w = float(wavelength)
    if not w > 0:
        raise ValueError(f"wavelength must be positive, got {wavelength!r} A")
    s = np.asarray(q, dtype=float) * w / (4.0 * np.pi)
    if s.size and np.nanmax(np.abs(s)) > 1.0 + 1e-12:
        raise ValueError(f"Q up to {np.nanmax(np.abs(q)):g} 1/A cannot be reached "
                         f"with a wavelength of {w:g} A (Q max is {4 * np.pi / w:g})")
    return 2.0 * np.degrees(np.arcsin(np.clip(s, -1.0, 1.0)))


def is_two_theta_label(label: Optional[str]) -> bool:
    """True for scan axes whose positions are 2-theta angles
    (``2Theta``, ``TwoTheta``, coupled ``2Theta-Omega`` scans...)."""
    low = (label or TWO_THETA).lower().replace(" ", "").replace("-", "")
    return "2theta" in low or "twotheta" in low or low.startswith("2th")


def is_q_label(label: Optional[str]) -> bool:
    """True for scan axes in momentum transfer: ``Q``, ``q``, ``Q (1/A)``,
    ``Q (Angstroms^-1)``, ``q_nm^-1``... (not words such as ``Quartz``)."""
    low = (label or "").strip().lower()
    return low == "q" or re.match(r"q\s*[(\[/_ ,]", low) is not None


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
        x: Scan axis positions, normally 2-theta in degrees (Q in 1/angstrom
            after :meth:`to_q`).
        y: Intensities, in ``y_unit`` (``"counts"`` or ``"cps"``).
        sigma: Optional standard uncertainties of ``y``.
        step_time: Counting time per step in seconds, if known.
        x_label: Name of the scan axis (``"2Theta"`` by default, ``"Q"`` for Q).
        y_unit: ``"counts"`` or ``"cps"``.
        metadata: Free-form per-scan values read from the file.
    """

    x: np.ndarray
    y: np.ndarray
    sigma: Optional[np.ndarray] = None
    step_time: Optional[float] = None
    x_label: str = TWO_THETA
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

    def to_q(self, wavelength: float) -> "Scan":
        """Copy of this scan with ``x`` as Q (1/angstrom) instead of 2-theta.

        Intensities and ``sigma`` are kept as they are. Raises ``ValueError``
        when the scan axis is not 2-theta.
        """
        if is_q_label(self.x_label):
            raise ValueError("scan axis is already Q")
        if not is_two_theta_label(self.x_label):
            raise ValueError(f"scan axis is {self.x_label!r}, not 2-theta: cannot convert to Q")
        s = copy.deepcopy(self)
        s.x = two_theta_to_q(self.x, wavelength)
        s.x_label = Q
        s.metadata["q_wavelength"] = float(wavelength)
        return s

    def to_two_theta(self, wavelength: float) -> "Scan":
        """Copy of a Q scan with ``x`` back in 2-theta degrees."""
        if not is_q_label(self.x_label):
            raise ValueError(f"scan axis is {self.x_label!r}, not Q")
        s = copy.deepcopy(self)
        s.x = q_to_two_theta(self.x, wavelength)
        s.x_label = TWO_THETA
        s.metadata.pop("q_wavelength", None)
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

    def q_wavelength(self, wavelength: Optional[float] = None,
                     energy: Optional[float] = None) -> float:
        """The wavelength (angstrom) to use for 2-theta <-> Q.

        ``wavelength`` (angstrom) or ``energy`` (keV) win when given; otherwise
        the file's own Ka1 wavelength is used (taken from the anode tables when
        the file names only the anode). Raises ``ValueError`` when neither the
        arguments nor the file give one.
        """
        if wavelength is not None and energy is not None:
            raise ValueError("give either wavelength or energy, not both")
        if wavelength is not None:
            w = float(wavelength)
            if not w > 0:
                raise ValueError(f"wavelength must be positive, got {wavelength!r} A")
            return w
        if energy is not None:
            return energy_to_wavelength(energy)
        w = self.wavelength.filled().alpha1
        if w is None or not w > 0:
            raise ValueError("the file holds no wavelength: give wavelength (A) or energy (keV)")
        return float(w)

    def to_q(self, wavelength: Optional[float] = None, *,
             energy: Optional[float] = None) -> "Pattern":
        """Copy of this pattern with every scan's x axis in Q (1/angstrom).

        ``Q = 4 pi sin(theta) / lambda``. The wavelength is the file's own Ka1
        unless ``wavelength`` (angstrom) or ``energy`` (keV, converted with
        ``lambda = 12.398 / E``) is given; see :meth:`q_wavelength`. For a lab
        source with a Ka1/Ka2 doublet the Ka1 line is used, as peaks are
        indexed on it.
        """
        w = self.q_wavelength(wavelength, energy)
        p = copy.deepcopy(self)
        p.scans = [s.to_q(w) for s in self.scans]
        p.metadata["q_wavelength"] = w
        return p

    def to_two_theta(self, wavelength: Optional[float] = None, *,
                     energy: Optional[float] = None) -> "Pattern":
        """Inverse of :meth:`to_q`. With no argument the wavelength used by
        :meth:`to_q` (or else the file's Ka1) is used."""
        if wavelength is None and energy is None:
            wavelength = self.metadata.get("q_wavelength")
        w = self.q_wavelength(wavelength, energy)
        p = copy.deepcopy(self)
        p.scans = [s.to_two_theta(w) for s in self.scans]
        p.metadata.pop("q_wavelength", None)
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
