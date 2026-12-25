"""Probabilistic fatigue life: input scatter -> distribution of life -> probability of failure.

The fatigue life of one bracket is written as

    life = L(x, zeta; k_psd, X_s) * Delta * eps

    x       geometry (t_b, t_w, r_f, d_h) and component mass: needs a new FE solve
    zeta    modal damping: needs only a new modal superposition of the same FE result
    k_psd   factor on the input PSD level: scales every spectral moment of the stress, exact
    X_s     factor on the fatigue strength (S-N curve shifted in stress): closed form
    Delta   Miner damage sum at failure; eps = model error factor on life

The FE runs give the spectral moments m0, m1, m2, m4 of the von Mises stress PSD at the hot spot for
each excitation axis. A quadratic response surface maps (x, ln zeta) to the log moments, and Dirlik's
damage is evaluated in closed form from the moments, so one Monte Carlo sample costs microseconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import gammaln
from scipy.stats import norm, qmc

from . import fatigue as fat
from .vibration import frequency_grid, vm_psd

AXES = ("x", "y", "z")
ORDERS = (0, 1, 2, 4)


# ----------------------------------------------------------------------------- Dirlik from moments

def dirlik_life_hours(m0, m1, m2, m4, a, b):
    """Dirlik life in hours from spectral moments (arrays broadcast), for the curve S_a = a N^b.

    Closed form of the integral in fatigue.damage_dirlik: with Z = range / (2 sqrt(m0)),
    E[Z^m] = D1 Q^m Gamma(1 + m) + 2^(m/2) Gamma(1 + m/2) (D2 |R|^m + D3).
    """
    m0, m1, m2, m4, a, b = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (m0, m1, m2, m4, a, b)))
    m = -1.0 / b
    xm = (m1 / m0) * np.sqrt(m2 / m4)
    g = m2 / np.sqrt(m0 * m4)
    D1 = 2 * (xm - g ** 2) / (1 + g ** 2)
    # D1 -> 0 is the narrow-band limit. Moments from a response surface can give a slightly negative
    # D1 there (2 of 1e6 samples, damping near 0.005); the exponential term is then dropped.
    ok = D1 > 0
    D1 = np.where(ok, D1, 0.0)
    R = (g - xm - D1 ** 2) / (1 - g - D1 + D1 ** 2)
    D2 = (1 - g - D1 + D1 ** 2) / (1 - R)
    D3 = 1 - D1 - D2
    Q = np.where(ok, 1.25 * (g - D3 - D2 * R) / np.where(ok, D1, 1.0), 1.0)
    ez = (D1 * Q ** m * np.exp(gammaln(1 + m))
          + 2 ** (m / 2) * np.exp(gammaln(1 + m / 2)) * (D2 * np.abs(R) ** m + D3))
    peak_rate = np.sqrt(m4 / m2)
    damage_per_s = peak_rate * (np.sqrt(m0) / a) ** m * ez
    return 1.0 / (damage_per_s * fat.HOUR)


def sn_parallel(sn: fat.SNCurve, x_s):
    """S-N curve shifted in stress by the factor x_s, slope unchanged. Returns (a, b)."""
    return sn.a * np.asarray(x_s, dtype=float), np.full(np.shape(x_s), sn.b)


def sn_pivot(S_ut: float, ka: float, kb: float, x_s, f: float = 0.9):
    """Shigley curve with only the endurance limit scaled by x_s; the point f S_ut at 1e3 cycles stays.
    The slope changes, so the scatter grows with the number of cycles. Returns (a, b).
    S_e is capped at 0.9 f S_ut so that the curve keeps a negative slope for extreme samples."""
    S_e = np.minimum(ka * kb * 0.5 * S_ut * np.asarray(x_s, dtype=float), 0.9 * f * S_ut)
    return (f * S_ut) ** 2 / S_e, -np.log10(f * S_ut / S_e) / 3.0


# ----------------------------------------------------------------------------- FE post-processing

def hot_spot_moments(res, lc, zetas, n_cand: int = 500, zeta_full=(0.02,)) -> list[dict]:
    """Spectral moments of the von Mises stress PSD at the hot spot (largest RMS) for every damping
    ratio in `zetas` and every excitation axis, from one FE result (`analysis.DesignResult`).

    The full surface is scanned at the damping ratios `zeta_full`; the union of the `n_cand` highest
    RMS nodes of those scans is then searched for all other damping ratios. (For the released design a
    scan at 0.005, 0.02 and 0.08 gave the same hot node for every damping ratio, so one scan is used.)
    """
    from .problem import SN
    surf = np.zeros(res.mesh.n_nodes, bool)
    surf[res.mesh.surface_nodes()] = True
    idx_all = np.where(res.region & surf)[0]
    f_lo, f_hi = lc.psd_band
    cand = {}
    for k, ax in enumerate(AXES):
        keep = set()
        for z in zeta_full:
            fg = frequency_grid(f_lo, f_hi, res.freq, z)
            S = vm_psd(fg, res.freq, res.gamma[:, k], res.modal_s[:, idx_all, :], z, lc.psd(fg))
            rms = np.sqrt(np.trapezoid(S, fg, axis=0))
            keep.update(idx_all[np.argsort(rms)[-n_cand:]].tolist())
        cand[ax] = np.array(sorted(keep))
    rows = []
    for z in zetas:
        fg = frequency_grid(f_lo, f_hi, res.freq, z)
        psd_in = lc.psd(fg)
        for k, ax in enumerate(AXES):
            idx = cand[ax]
            S = vm_psd(fg, res.freq, res.gamma[:, k], res.modal_s[:, idx, :], z, psd_in)
            j = int(np.argmax(np.trapezoid(S, fg, axis=0)))
            mom = fat.spectral_moments(fg, S[:, j])
            rows.append(dict(zeta=float(z), axis=ax, hot_node=int(idx[j]),
                             m0=float(mom[0]), m1=float(mom[1]), m2=float(mom[2]), m4=float(mom[4]),
                             life_h=float(fat.life_hours(fat.damage_dirlik(fg, S[:, j], SN, fat.HOUR)))))
    return rows


# ----------------------------------------------------------------------------- sampling

def latin_hypercube(lo, hi, n: int, seed: int) -> np.ndarray:
    """Space-filling sample of the box [lo, hi] (n, d)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    u = qmc.LatinHypercube(d=len(lo), seed=seed, optimization="random-cd").random(n)
    return lo + u * (hi - lo)


# ----------------------------------------------------------------------------- response surface

def quad_features(X: np.ndarray, cross: bool = True) -> np.ndarray:
    """1, x_i, x_i^2 and (optionally) x_i x_j for the columns of X."""
    X = np.atleast_2d(X)
    cols = [np.ones(len(X))] + [X[:, i] for i in range(X.shape[1])] + [X[:, i] ** 2 for i in range(X.shape[1])]
    if cross:
        cols += [X[:, i] * X[:, j] for i in range(X.shape[1]) for j in range(i + 1, X.shape[1])]
    return np.stack(cols, axis=1)


@dataclass
class ResponseSurface:
    """Least-squares polynomial in standardised inputs. kind = 'linear', 'quad' (no cross terms between
    the geometry variables) or 'full' (all cross terms). The last input column is ln(zeta); its cross
    terms with the other inputs are kept in 'quad' as well."""
    center: np.ndarray
    scale: np.ndarray
    kind: str = "quad"
    coef: np.ndarray | None = None

    def _phi(self, X):
        Z = (np.atleast_2d(X) - self.center) / self.scale
        if self.kind == "linear":
            return np.column_stack([np.ones(len(Z)), Z])
        if self.kind == "full":
            return quad_features(Z, cross=True)
        zc = Z[:, -1:]
        return np.column_stack([quad_features(Z, cross=False), Z[:, :-1] * zc])

    def fit(self, X, Y):
        self.coef, *_ = np.linalg.lstsq(self._phi(X), np.atleast_2d(Y.T).T, rcond=None)
        return self

    def predict(self, X):
        return self._phi(X) @ self.coef


# ----------------------------------------------------------------------------- inputs

@dataclass
class Inputs:
    """Scatter of the inputs. Sources are listed in docs/reliability_predictions.md and the README."""
    zeta_median: float = 0.02
    zeta_cov: float = 0.30          # lognormal
    psd_sigma_db: float = 1.5       # lognormal factor on the PSD level, +/-3 dB = +/-2 sigma
    strength_cov: float = 0.177     # lognormal factor on fatigue strength: sqrt(0.138^2 + 0.110^2)
    miner_cov: float = 0.30         # lognormal, median 1 (Wirsching 1984)
    model_median: float = 0.85      # factor on life: design mesh over-predicts life
    model_sigma_ln: float = 0.15
    tol: dict = field(default_factory=lambda: {"t_b": 0.2, "t_w": 0.2, "r_f": 0.5, "d_h": 0.2})  # = 3 sigma
    mass_mean: float = 2.0
    mass_sigma: float = 0.05

    NAMES = ("t_b", "t_w", "r_f", "d_h", "mass", "zeta", "psd", "strength", "miner", "model")

    @staticmethod
    def _sln(cov: float) -> float:
        return float(np.sqrt(np.log1p(cov ** 2)))

    def sigma_x(self, names) -> np.ndarray:
        return np.array([self.mass_sigma if n == "mass" else self.tol[n] / 3 for n in names])

    def transform(self, u: np.ndarray, nominal: dict, xnames) -> dict:
        """Map uniform(0,1) columns (order of NAMES, absent geometry variables skipped) to inputs."""
        names = [n for n in self.NAMES if n in xnames or n not in ("t_b", "t_w", "r_f", "d_h")]
        z = dict(zip(names, norm.ppf(u).T))
        sx = dict(zip(xnames, self.sigma_x(xnames)))
        out = {n: (self.mass_mean if n == "mass" else nominal[n]) + sx[n] * z[n] for n in xnames}
        out["zeta"] = self.zeta_median * np.exp(self._sln(self.zeta_cov) * z["zeta"])
        out["psd"] = 10 ** (self.psd_sigma_db / 10 * z["psd"])
        out["strength"] = np.exp(self._sln(self.strength_cov) * z["strength"])
        out["miner"] = np.exp(self._sln(self.miner_cov) * z["miner"])
        out["model"] = self.model_median * np.exp(self.model_sigma_ln * z["model"])
        return out

    def names(self, xnames) -> list[str]:
        return [n for n in self.NAMES if n in xnames or n not in ("t_b", "t_w", "r_f", "d_h")]


# ----------------------------------------------------------------------------- life model

@dataclass
class LifeModel:
    """Response surfaces of the log moments per axis -> life for sampled inputs."""
    xnames: list
    surfaces: dict           # axis -> ResponseSurface with 4 outputs (ln m0, ln m1, ln m2, ln m4)
    S_ut: float
    ka: float
    kb: float
    sn_model: str = "parallel"   # or 'pivot'

    def moments(self, s: dict, axis: str):
        X = np.column_stack([s[n] for n in self.xnames] + [np.log(s["zeta"])])
        lm = self.surfaces[axis].predict(X)
        k = np.asarray(s["psd"])[:, None] if np.ndim(s["psd"]) else s["psd"]
        return (np.exp(lm) * k).T

    def sn(self, x_s):
        if self.sn_model == "pivot":
            return sn_pivot(self.S_ut, self.ka, self.kb, x_s)
        return sn_parallel(fat.SNCurve.shigley(self.S_ut, self.ka, self.kb), x_s)

    def life(self, s: dict) -> np.ndarray:
        """Worst-axis life in hours for a dict of sampled inputs (arrays of equal length)."""
        a, b = self.sn(s["strength"])
        L = np.min([dirlik_life_hours(*self.moments(s, ax), a, b) for ax in AXES], axis=0)
        return L * s["miner"] * s["model"]


# ----------------------------------------------------------------------------- statistics

def wilson_interval(k, n, conf: float = 0.95):
    """Wilson score interval for a binomial proportion (k failures in n samples)."""
    z = norm.ppf(0.5 + conf / 2)
    p = np.asarray(k, float) / n
    den = 1 + z ** 2 / n
    mid = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return mid - half, mid + half


def sobol_indices(func, d: int, n: int, seed: int = 0):
    """First-order (Saltelli 2010) and total (Jansen 1999) Sobol indices of func(u), u in (0,1)^d.
    Costs n (d + 2) evaluations. Returns (S1, ST)."""
    u = qmc.Sobol(d=2 * d, seed=seed).random(n)
    u = np.clip(u, 1e-12, 1 - 1e-12)
    A, B = u[:, :d], u[:, d:]
    fA, fB = func(A), func(B)
    var = np.var(np.concatenate([fA, fB]))
    S1, ST = np.empty(d), np.empty(d)
    for i in range(d):
        AB = A.copy()
        AB[:, i] = B[:, i]
        fAB = func(AB)
        S1[i] = np.mean(fB * (fAB - fA)) / var
        ST[i] = 0.5 * np.mean((fA - fAB) ** 2) / var
    return S1, ST
