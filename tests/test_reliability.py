"""Unit tests of the reliability code (no CalculiX run)."""

import numpy as np
import pytest
from scipy.stats import norm

from bracketfea import fatigue as fat
from bracketfea import reliability as rel


def _bimodal_psd():
    f = np.linspace(20, 1000, 20001)
    S = 30.0 * np.exp(-0.5 * ((f - 108) / 2.0) ** 2) + 0.4 * np.exp(-0.5 * ((f - 420) / 8.0) ** 2) + 0.01
    return f, S


def test_dirlik_closed_form_matches_numerical_integral():
    sn = fat.SNCurve.shigley(380.0, 0.81, 0.9)
    f, S = _bimodal_psd()
    m = fat.spectral_moments(f, S)
    life_num = fat.life_hours(fat.damage_dirlik(f, S, sn, fat.HOUR))
    life_cf = rel.dirlik_life_hours(m[0], m[1], m[2], m[4], sn.a, sn.b)
    assert float(life_cf) == pytest.approx(life_num, rel=5e-3)


def test_life_scales_with_psd_level_and_strength():
    sn = fat.SNCurve.shigley(380.0, 0.81, 0.9)
    f, S = _bimodal_psd()
    m = np.array([fat.spectral_moments(f, S)[k] for k in rel.ORDERS])
    L1 = rel.dirlik_life_hours(*m, sn.a, sn.b)
    L2 = rel.dirlik_life_hours(*(2.0 * m), sn.a, sn.b)             # PSD level x 2
    assert L2 / L1 == pytest.approx(2.0 ** (-sn.m / 2), rel=1e-9)
    a, b = rel.sn_parallel(sn, 1.1)
    assert rel.dirlik_life_hours(*m, a, b) / L1 == pytest.approx(1.1 ** sn.m, rel=1e-9)


def test_pivot_curve_keeps_the_1e3_point():
    sn = fat.SNCurve.shigley(380.0, 0.81, 0.9)
    a, b = rel.sn_pivot(380.0, 0.81, 0.9, 1.0)
    assert (a, b) == pytest.approx((sn.a, sn.b))
    a, b = rel.sn_pivot(380.0, 0.81, 0.9, 0.8)
    assert a * 1e3 ** b == pytest.approx(0.9 * 380.0)
    assert a * 1e6 ** b == pytest.approx(0.8 * sn.endurance())


def test_response_surface_recovers_a_quadratic():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    y = 1.0 + X @ [0.5, -0.2, 0.3] + 0.1 * X[:, 0] ** 2 + 0.05 * X[:, 0] * X[:, 2] + 0.2 * X[:, 2] ** 2
    for kind in ("quad", "full"):
        rs = rel.ResponseSurface(np.zeros(3), np.ones(3), kind).fit(X, y[:, None])
        Xn = rng.normal(size=(10, 3))
        yn = 1.0 + Xn @ [0.5, -0.2, 0.3] + 0.1 * Xn[:, 0] ** 2 + 0.05 * Xn[:, 0] * Xn[:, 2] + 0.2 * Xn[:, 2] ** 2
        assert np.allclose(rs.predict(Xn)[:, 0], yn)


def test_latin_hypercube_is_stratified():
    x = rel.latin_hypercube([0.0, 10.0], [1.0, 20.0], 16, seed=1)
    assert sorted(np.floor(x[:, 0] * 16).astype(int)) == list(range(16))
    assert sorted(np.floor((x[:, 1] - 10) / 10 * 16).astype(int)) == list(range(16))


def test_wilson_interval():
    lo, hi = rel.wilson_interval(50, 100)
    assert (lo, hi) == pytest.approx((0.4038, 0.5962), abs=1e-3)
    lo, hi = rel.wilson_interval(0, 100)
    assert lo == pytest.approx(0.0, abs=1e-12) and hi == pytest.approx(0.0370, abs=1e-3)


def test_sobol_indices_of_an_additive_function():
    c = np.array([3.0, 2.0, 1.0, 0.0])
    S1, ST = rel.sobol_indices(lambda u: norm.ppf(u) @ c, d=4, n=2 ** 14, seed=0)
    assert np.allclose(S1, c ** 2 / np.sum(c ** 2), atol=0.02)
    assert np.allclose(ST, c ** 2 / np.sum(c ** 2), atol=0.02)


def test_inputs_transform_medians_and_order():
    inp = rel.Inputs()
    nominal = dict(t_b=10.0, t_w=7.0, r_f=8.0, d_h=0.0)
    xn = ["t_b", "t_w", "r_f", "mass"]
    assert inp.names(xn) == ["t_b", "t_w", "r_f", "mass", "zeta", "psd", "strength", "miner", "model"]
    s = inp.transform(np.full((1, 9), 0.5), nominal, xn)
    assert s["t_w"][0] == 7.0 and s["mass"][0] == 2.0 and s["zeta"][0] == pytest.approx(0.02)
    assert s["psd"][0] == 1.0 and s["strength"][0] == 1.0 and s["model"][0] == pytest.approx(0.85)
    u = np.full((1, 9), 0.5)
    u[0, 5] = norm.cdf(2.0)                       # PSD level at +2 sigma = +3 dB
    assert inp.transform(u, nominal, xn)["psd"][0] == pytest.approx(10 ** 0.3)


def test_dirlik_closed_form_narrow_band_limit():
    """D1 <= 0 (possible for moments from a response surface): finite life, close to the narrow-band formula."""
    sn = fat.SNCurve.shigley(380.0, 0.81, 0.9)
    f = np.linspace(99.5, 100.5, 2001)
    S = 500.0 * np.exp(-0.5 * ((f - 100) / 0.05) ** 2)
    m = fat.spectral_moments(f, S)
    life_nb = fat.life_hours(fat.damage_narrowband(f, S, sn, fat.HOUR))
    life = rel.dirlik_life_hours(m[0], m[1] * (1 - 1e-6), m[2], m[4], sn.a, sn.b)   # pushes D1 below zero
    assert np.isfinite(life) and float(life) == pytest.approx(life_nb, rel=0.02)
