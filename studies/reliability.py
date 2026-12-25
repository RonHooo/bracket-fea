"""Fatigue reliability of the released bracket and of the next-lightest feasible DOE designs.

Reads the FE runs of studies/reliability_fe.py, fits the response surfaces, checks them on held-out FE
runs, and propagates the input scatter with Monte Carlo. See docs/reliability_predictions.md for the
input distributions and the predictions that were written down first.

    PYTHONPATH=. .venv/bin/python studies/reliability.py                    # everything except the FE check
    PYTHONPATH=. .venv/bin/python studies/reliability.py --direct-check 12  # + fresh FE runs at MC samples
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from bracketfea import fatigue as fat
from bracketfea.problem import KA, KB, SN, S_UT, Requirements
from bracketfea.reliability import (AXES, Inputs, LifeModel, ResponseSurface, dirlik_life_hours,
                                    sobol_indices, wilson_interval)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/reliability"
GEOM = ("t_b", "t_w", "r_f", "d_h")
MOM = ["m0", "m1", "m2", "m4"]
MAIN = "BRK-001"
N_MC = 1_000_000
SEED = 0
REQ = Requirements()


# ----------------------------------------------------------------------------- response surfaces

def xnames_of(df: pd.DataFrame) -> list:
    return [k for k in GEOM if df[k].iloc[0] > 0] + ["mass"]


def fit_design(df: pd.DataFrame, inp: Inputs, kind: str = "quad", runs=None):
    """Response surfaces of the log moments (per axis) and of f1 for one design."""
    xn = xnames_of(df)
    nom = df[df.split == "nominal"].iloc[0]
    center = np.array([nom[n] for n in xn] + [np.log(inp.zeta_median)])
    scale = np.append(inp.sigma_x(xn), Inputs._sln(inp.zeta_cov))
    tr = df[df.split.isin(["nominal", "train"]) & (df.zeta_kind == "grid")]
    if runs is not None:                                   # bootstrap: resampled FE runs
        tr = pd.concat([tr[tr.run == r] for r in runs])
    surf = {}
    for ax in AXES:
        t = tr[tr.axis == ax]
        X = np.column_stack([t[xn].to_numpy(), np.log(t.zeta)])
        surf[ax] = ResponseSurface(center, scale, kind).fit(X, np.log(t[MOM].to_numpy()))
    one = tr[(tr.axis == "x") & np.isclose(tr.zeta, 0.02)]
    n_full = 1 + 2 * len(xn) + len(xn) * (len(xn) - 1) // 2          # coefficients of a full quadratic
    f1 = ResponseSurface(center[:-1], scale[:-1], "full" if one.run.nunique() >= 2 * n_full else "linear")
    f1.fit(one[xn].to_numpy(), one[["f1"]].to_numpy())
    model = LifeModel(xnames=xn, surfaces=surf, S_ut=S_UT, ka=KA, kb=KB)
    return model, f1, {n: float(nom[n]) for n in GEOM}


def fe_life(df: pd.DataFrame) -> pd.DataFrame:
    """Worst-axis FE life per (run, zeta), from the numerical Dirlik integral stored with the runs."""
    keys = ["run", "split", "zeta_kind", "zeta"]
    return df.groupby(keys, as_index=False).agg(life_fe=("life_h", "min"))


def surface_life(model: LifeModel, df: pd.DataFrame) -> np.ndarray:
    """Deterministic life from the response surface at the rows of df (one row per run and zeta)."""
    s = {n: df[n].to_numpy() for n in model.xnames}
    s.update(zeta=df.zeta.to_numpy(), psd=np.ones(len(df)), strength=np.ones(len(df)),
             miner=np.ones(len(df)), model=np.ones(len(df)))
    return model.life(s)


def validate(df: pd.DataFrame, inp: Inputs, name: str) -> list[dict]:
    rows = []
    for kind in ("linear", "quad", "full"):
        if kind == "full" and name != MAIN:      # too few runs for all cross terms
            continue
        model, f1s, _ = fit_design(df, inp, kind)
        one = df[df.axis == "x"].merge(fe_life(df), on=["run", "split", "zeta_kind", "zeta"])
        err = np.log(surface_life(model, one) / one.life_fe)
        for label, mask in (("train runs, grid damping", one.split.isin(["nominal", "train"]) & (one.zeta_kind == "grid")),
                            ("train runs, off-grid damping", one.split.isin(["nominal", "train"]) & (one.zeta_kind == "off")),
                            ("held-out runs", one.split == "test")):
            e = err[mask]
            rows.append(dict(design=name, surface=kind, data=label, n=int(mask.sum()),
                             n_fe_runs=int(one[mask].run.nunique()),
                             rms_ln_life=float(np.sqrt(np.mean(e ** 2))), max_abs_ln_life=float(np.abs(e).max()),
                             bias_ln_life=float(e.mean())))
        t = one[(one.split == "test") & np.isclose(one.zeta, 0.02)]
        ef = f1s.predict(t[model.xnames].to_numpy())[:, 0] - t.f1
        rows[-1].update(f1_rms_hz=float(np.sqrt(np.mean(ef ** 2))), f1_max_abs_hz=float(np.abs(ef).max()))
    return rows


# ----------------------------------------------------------------------------- Monte Carlo

def sample(inp: Inputs, nominal: dict, xn, u10: np.ndarray) -> dict:
    """u10 has the 10 columns of Inputs.NAMES; designs without a hole skip the d_h column, so all
    designs see the same random numbers for the shared inputs (common random numbers)."""
    cols = [i for i, n in enumerate(Inputs.NAMES) if n in inp.names(xn)]
    return inp.transform(u10[:, cols], nominal, xn)


def mc_life(model, f1s, nominal, inp, u10, chunk: int = 200_000):
    life, f1 = [], []
    for k in range(0, len(u10), chunk):
        s = sample(inp, nominal, model.xnames, u10[k:k + chunk])
        life.append(model.life(s))
        f1.append(f1s.predict(np.column_stack([s[n] for n in model.xnames]))[:, 0])
    return np.concatenate(life), np.concatenate(f1)


def stats(life, f1) -> dict:
    n = len(life)
    k = int((life < REQ.life_min_h).sum())
    lo, hi = wilson_interval(k, n)
    return dict(n=n, n_not_finite=int((~np.isfinite(life)).sum()), pf=k / n, pf_lo=float(lo), pf_hi=float(hi), life_median_h=float(np.median(life)),
                life_p05_h=float(np.quantile(life, 0.05)), life_p95_h=float(np.quantile(life, 0.95)),
                life_p01_h=float(np.quantile(life, 0.01)), sigma_ln_life=float(np.std(np.log(life))),
                p_f1_below_min=float((f1 < REQ.f1_min).mean()),
                p_any=float(((life < REQ.life_min_h) | (f1 < REQ.f1_min)).mean()), f1_mean=float(f1.mean()), f1_std=float(f1.std()))


def fosm(model, nominal, inp) -> dict:
    """First-order check: linearise ln(life) in the standard normal inputs at the median point."""
    names = inp.names(model.xnames)
    d = len(names)

    def lnlife(z):
        return np.log(model.life(inp.transform(norm.cdf(np.atleast_2d(z)), nominal, model.xnames)))

    h = 0.05
    g = np.array([(lnlife(h * np.eye(d)[i]) - lnlife(-h * np.eye(d)[i]))[0] / (2 * h) for i in range(d)])
    mu = float(lnlife(np.zeros(d))[0])
    sig = float(np.sqrt(np.sum(g ** 2)))
    return dict(mu_ln_life=mu, sigma_ln_life=sig, median_life_h=float(np.exp(mu)),
                beta=float((mu - np.log(REQ.life_min_h)) / sig),
                pf=float(norm.cdf((np.log(REQ.life_min_h) - mu) / sig)),
                gradient=dict(zip(names, g.tolist())), variance_share=dict(zip(names, (g ** 2 / sig ** 2).tolist())))


# ----------------------------------------------------------------------------- direct FE check

def direct_check(n: int, models: dict, inp: Inputs, threads: int) -> pd.DataFrame:
    """Fresh FE runs at Monte Carlo samples of ALL inputs, analysed with the original code path
    (analysis.random_vibration, numerical Dirlik integral) and compared with the response surface."""
    from bracketfea.analysis import design_mesh_settings, run_design
    from bracketfea.geometry import BracketParams
    from bracketfea.problem import LoadCase
    from bracketfea.vibration import PSD
    model, _, nominal = models[MAIN]
    u = np.random.default_rng(12345).uniform(size=(n, 10))
    s = sample(inp, nominal, model.xnames, u)
    pred = model.life(s) / (s["miner"] * s["model"])        # FE cannot check these two factors
    ms = design_mesh_settings(BracketParams(**nominal))
    rows = []
    for i in range(n):
        t0 = time.perf_counter()
        prm = {k: float(s[k][i]) for k in GEOM}
        lvl = 0.02 * float(s["psd"][i])
        lc = LoadCase(comp_mass_kg=float(s["mass"][i]), zeta=float(s["zeta"][i]),
                      psd=PSD(freqs=(20.0, 1000.0), levels=(lvl, lvl)))
        r = run_design(BracketParams(**prm), lc=lc, ms=ms, threads=threads)
        sn = fat.SNCurve(a=SN.a * float(s["strength"][i]), b=SN.b)
        life = min(fat.life_hours(fat.damage_dirlik(v["f"], v["psd_hot"], sn, fat.HOUR)) for v in r.random.values())
        rows.append(dict(sample=i, **prm, mass=float(s["mass"][i]), zeta=float(s["zeta"][i]), psd_g2hz=lvl,
                         strength=float(s["strength"][i]), life_fe_h=life, life_surface_h=float(pred[i]),
                         ln_ratio=float(np.log(pred[i] / life)), t_wall=time.perf_counter() - t0))
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direct-check", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--bootstrap", type=int, default=200)
    args = ap.parse_args()
    t_start = time.perf_counter()
    inp = Inputs()
    fe = pd.read_csv(OUT / "fe_runs.csv")
    names = list(dict.fromkeys(fe.design))
    summary = dict(requirement_h=REQ.life_min_h, n_mc=N_MC, seed=SEED, inputs={
        k: v for k, v in inp.__dict__.items()}, sn=dict(a=SN.a, b=SN.b, m=SN.m))

    # 1. response surfaces and their test on held-out FE runs
    val = pd.DataFrame([r for n in names for r in validate(fe[fe.design == n], inp, n)])
    val.to_csv(OUT / "surface_validation.csv", index=False)
    print(val.to_string(), flush=True)
    # surface used: for the released design the one with the lowest held-out error; the other designs
    # have 13 FE runs each, so they use the linear surface
    held = val[(val.design == MAIN) & (val.data == "held-out runs")].set_index("surface").rms_ln_life
    kinds = {n: (held.idxmin() if n == MAIN else "linear") for n in names}
    summary["surface_kind"] = kinds
    models = {n: fit_design(fe[fe.design == n], inp, kinds[n]) for n in names}
    runs = fe.drop_duplicates(["design", "run"])
    summary["fe_runs"] = dict(n=int(len(runs)), wall_s_total=float(runs.t_wall.sum()),
                              wall_s_mean=float(runs.t_wall.mean()),
                              per_design=runs.groupby(["design", "split"]).size().unstack(fill_value=0).T.to_dict())

    # 2. Monte Carlo, the same random numbers for every design
    u = np.random.default_rng(SEED).uniform(size=(N_MC, 10))
    rows, lives = [], {}
    for n in names:
        model, f1s, nominal = models[n]
        life, f1 = mc_life(model, f1s, nominal, inp, u)
        lives[n] = life
        d = fe[(fe.design == n) & (fe.split == "nominal")]
        det = d[np.isclose(d.zeta, 0.02) & (d.zeta_kind == "grid")]
        rows.append(dict(design=n, **nominal, bracket_mass_kg=float(det.bracket_mass_kg.iloc[0]),
                         f1_nominal=float(det.f1.iloc[0]), life_deterministic_h=float(det.life_h.min()),
                         **stats(life, f1), fosm_pf=fosm(model, nominal, inp)["pf"]))
    des = pd.DataFrame(rows)
    des["rank_mass"] = des.bracket_mass_kg.rank().astype(int)
    des["rank_pf"] = des.pf.rank().astype(int)
    des["rank_p_any"] = des.p_any.rank().astype(int)
    for n in names:                                    # paired comparison against the released design
        diff = (lives[n] < REQ.life_min_h).astype(float) - (lives[MAIN] < REQ.life_min_h)
        des.loc[des.design == n, "pf_minus_released"] = diff.mean()
        des.loc[des.design == n, "pf_diff_se"] = diff.std() / np.sqrt(N_MC)
    des.to_csv(OUT / "designs.csv", index=False)
    print(des.T.to_string(), flush=True)

    model, f1s, nominal = models[MAIN]
    life = lives[MAIN]
    main_row = des[des.design == MAIN].iloc[0]
    summary["released"] = {k: (v if isinstance(v, str) else float(v)) for k, v in main_row.items()}

    # failure probability of the released design with each surface kind (same random numbers)
    summary["pf_by_surface_kind"] = {
        kd: float((mc_life(*fit_design(fe[fe.design == MAIN], inp, kd)[:2], nominal, inp, u[:200_000])[0]
                   < REQ.life_min_h).mean()) for kd in ("linear", "quad", "full")}

    # 3. convergence of the failure probability with the number of samples
    ns = np.unique(np.round(np.geomspace(100, N_MC, 41)).astype(int))
    k = np.cumsum(life < REQ.life_min_h)[ns - 1]
    lo, hi = wilson_interval(k, ns)
    conv = pd.DataFrame(dict(n=ns, pf=k / ns, pf_lo=lo, pf_hi=hi))
    conv.to_csv(OUT / "convergence.csv", index=False)
    # scatter between independent seeds at smaller n
    rep = []
    for n_s in (1_000, 10_000, 100_000):
        pfs = [float((mc_life(model, f1s, nominal, inp, np.random.default_rng(100 + j).uniform(size=(n_s, 10)))[0]
                      < REQ.life_min_h).mean()) for j in range(20)]
        rep.append(dict(n=n_s, pf_mean=float(np.mean(pfs)), pf_std_20_seeds=float(np.std(pfs, ddof=1)),
                        binomial_se=float(np.sqrt(main_row.pf * (1 - main_row.pf) / n_s))))
    summary["seed_scatter"] = rep

    # 4. Sobol indices of ln(life)
    sn_names = inp.names(model.xnames)
    S1, ST = sobol_indices(lambda uu: np.log(model.life(inp.transform(uu, nominal, model.xnames))),
                           d=len(sn_names), n=2 ** 16, seed=SEED)
    sob = pd.DataFrame(dict(input=sn_names, S1=S1, ST=ST)).sort_values("ST", ascending=False)
    sob.to_csv(OUT / "sobol.csv", index=False)
    print(sob.to_string(), flush=True)
    summary["sobol_sum_S1"] = float(S1.sum())

    # 5. checks
    fo = fosm(model, nominal, inp)
    summary["check_first_order"] = dict(**fo, pf_mc=float(main_row.pf))
    nomrun = fe[(fe.design == MAIN) & (fe.split == "nominal") & (fe.zeta_kind == "grid")]
    y = nomrun[nomrun.axis == "y"].sort_values("zeta")
    worst = nomrun.groupby("zeta").life_h.min()
    slope = np.polyfit(np.log(worst.index), np.log(worst.values), 1)[0]
    local = np.gradient(np.log(worst.values), np.log(worst.index))
    summary["check_damping_exponent"] = dict(
        theory_single_mode=SN.m / 2, fe_fit_0p005_to_0p08=float(slope),
        fe_local_at_0p02=float(local[len(local) // 2]), fe_local_min=float(local.min()),
        fe_local_max=float(local.max()),
        m0_exponent_fit=float(np.polyfit(np.log(y.zeta), np.log(y.m0), 1)[0]),
        hot_axis_by_zeta={f"{z:.4f}": nomrun[np.isclose(nomrun.zeta, z)].set_index("axis").life_h.idxmin()
                          for z in worst.index})
    # closed-form Dirlik (from stored moments) vs the numerical integral stored with every FE row
    cf = dirlik_life_hours(fe.m0, fe.m1, fe.m2, fe.m4, SN.a, SN.b)
    summary["check_closed_form_dirlik"] = dict(n_rows=int(len(fe)),
                                               max_abs_rel_diff=float(np.abs(cf / fe.life_h - 1).max()))

    # 6. what if the assumed scatter is different (released design)
    cases = {"base case": inp,
             "S-N: only the endurance limit scatters (pivot at 1e3 cycles)": inp,
             "damping COV 0.15": replace(inp, zeta_cov=0.15),
             "damping COV 0.50": replace(inp, zeta_cov=0.50),
             "PSD sigma 0.75 dB": replace(inp, psd_sigma_db=0.75),
             "PSD sigma 3 dB": replace(inp, psd_sigma_db=3.0),
             "strength COV 0.10": replace(inp, strength_cov=0.10),
             "no mesh bias (model median 1.0)": replace(inp, model_median=1.0),
             "damping median 0.03": replace(inp, zeta_median=0.03),
             "tolerances and component mass only": replace(inp, zeta_cov=1e-9, psd_sigma_db=1e-9, strength_cov=1e-9,
                                                           miner_cov=1e-9, model_sigma_ln=1e-9, model_median=1.0)}
    wi = []
    for label, ii in cases.items():
        mdl = replace(model, sn_model="pivot") if "pivot" in label else model
        st = stats(*mc_life(mdl, f1s, nominal, ii, u[:200_000]))
        wi.append(dict(case=label, pf=st["pf"], pf_lo=st["pf_lo"], pf_hi=st["pf_hi"],
                       life_median_h=st["life_median_h"], sigma_ln_life=st["sigma_ln_life"]))
    wi = pd.DataFrame(wi)
    wi.to_csv(OUT / "what_if.csv", index=False)
    print(wi.to_string(), flush=True)

    # 7. margin needed for a target failure probability (base case)
    marg = []
    for target in (0.10, 0.01, 0.001):
        q = float(np.quantile(life, target))
        fac = REQ.life_min_h / q
        marg.append(dict(pf_target=target, life_quantile_h=q, life_factor_needed=fac,
                         stress_factor_needed=fac ** (-1 / SN.m), psd_level_allowed_g2hz=0.02 * fac ** (-2 / SN.m),
                         median_life_needed_h=float(np.median(life) * fac)))
    summary["margin"] = marg

    # 8. bootstrap of the FE training runs: how much does the response surface move Pf?
    tr_runs = fe[(fe.design == MAIN) & fe.split.isin(["nominal", "train"])].run.unique()
    rng = np.random.default_rng(SEED + 1)
    ub = u[:200_000]
    pfb = []
    for _ in range(args.bootstrap):
        mb, fb, _ = fit_design(fe[fe.design == MAIN], inp, kinds[MAIN], runs=rng.choice(tr_runs, len(tr_runs)))
        pfb.append(float((mc_life(mb, fb, nominal, inp, ub)[0] < REQ.life_min_h).mean()))
    summary["bootstrap_surface"] = dict(n_boot=args.bootstrap, n_mc=len(ub), pf_mean=float(np.mean(pfb)),
                                        pf_std=float(np.std(pfb, ddof=1)), pf_min=float(np.min(pfb)),
                                        pf_max=float(np.max(pfb)))

    # 9. optional: fresh FE runs at Monte Carlo samples
    dc_path = OUT / "direct_check.csv"
    if args.direct_check:
        direct_check(args.direct_check, models, inp, args.threads).to_csv(dc_path, index=False)
    if dc_path.exists():
        dc = pd.read_csv(dc_path)
        summary["check_direct_fe"] = dict(n=int(len(dc)), rms_ln_ratio=float(np.sqrt(np.mean(dc.ln_ratio ** 2))),
                                          max_abs_ln_ratio=float(dc.ln_ratio.abs().max()),
                                          mean_ln_ratio=float(dc.ln_ratio.mean()),
                                          same_side_of_1000h=int(((dc.life_fe_h < 1000) == (dc.life_surface_h < 1000)).sum()),
                                          wall_s=float(dc.t_wall.sum()))

    summary["wall_s_this_script"] = time.perf_counter() - t_start
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in summary if k.startswith(("check", "margin", "boot", "seed"))},
                     indent=1, default=float))
    plots(des, lives, sob, conv, val, fe, models, inp)


def plots(des, lives, sob, conv, val, fe, models, inp):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    bins = np.linspace(0, 8, 161)
    ax[0].hist(np.log10(lives[MAIN]), bins=bins, color="0.6", density=True)
    ax[0].axvline(3, color="r", lw=1.5, label="requirement 1000 h")
    r = des[des.design == MAIN].iloc[0]
    ax[0].axvline(np.log10(r.life_deterministic_h), color="k", ls="--", lw=1.2,
                  label=f"deterministic {r.life_deterministic_h:.0f} h")
    ax[0].set(xlabel="log10 fatigue life (h)", ylabel="probability density",
              title=f"{MAIN}: P(life < 1000 h) = {r.pf:.1%}")
    ax[0].legend(frameon=False, fontsize=8)
    for n in des.sort_values("bracket_mass_kg").design:
        x = np.sort(np.log10(lives[n][::200]))
        d = des[des.design == n].iloc[0]
        ax[1].plot(x, np.linspace(0, 1, len(x)), label=f"{n}  {d.bracket_mass_kg:.3f} kg  Pf {d.pf:.1%}",
                   lw=2.2 if n == MAIN else 1.2)
    ax[1].axvline(3, color="r", lw=1.5)
    ax[1].set(xlabel="log10 fatigue life (h)", ylabel="cumulative probability", xlim=(0, 8),
              title="Released design vs next-lightest DOE designs")
    ax[1].legend(frameon=False, fontsize=8, loc="lower right")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "life_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    s = sob.iloc[::-1]
    label = {"psd": "PSD level", "strength": "fatigue strength (S-N)", "zeta": "damping", "miner": "Miner sum",
             "model": "model error (mesh)", "mass": "component mass", "t_b": "t_b", "t_w": "t_w", "r_f": "r_f",
             "d_h": "d_h"}
    yy = np.arange(len(s))
    ax[0].barh(yy + 0.2, s.ST, height=0.38, color="0.35", label="total")
    ax[0].barh(yy - 0.2, s.S1, height=0.38, color="0.7", label="first order")
    ax[0].set_yticks(yy, [label[i] for i in s.input])
    ax[0].set(xlabel="Sobol index of ln(life)", title="What drives the scatter of the life")
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")
    ax[1].fill_between(conv.n, conv.pf_lo, conv.pf_hi, color="0.8", label="95 % Wilson interval")
    ax[1].plot(conv.n, conv.pf, "k-", lw=1.2, label="running estimate")
    ax[1].set(xscale="log", xlabel="Monte Carlo samples", ylabel="P(life < 1000 h)",
              title="Convergence of the failure probability")
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "sensitivity_convergence.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    d = fe[fe.design == MAIN]
    model = models[MAIN][0]
    one = d[d.axis == "x"].merge(fe_life(d), on=["run", "split", "zeta_kind", "zeta"])
    pred = surface_life(model, one)
    for split, c, lab in ((["nominal", "train"], "0.7", "training FE runs"), (["test"], "r", "held-out FE runs")):
        m = one.split.isin(split)
        ax[0].loglog(one.life_fe[m], pred[m], ".", color=c, ms=4, label=lab)
    lim = [one.life_fe.min(), one.life_fe.max()]
    ax[0].plot(lim, lim, "k-", lw=0.8)
    ax[0].set(xlabel="FE life (h)", ylabel="response surface life (h)",
              title=f"{MAIN}: response surface vs FE (9 + 2 damping ratios per run)")
    ax[0].legend(frameon=False, fontsize=8)
    m = one.split == "test"
    ax[1].semilogx(one.zeta[m], 100 * (pred[m] / one.life_fe[m] - 1), "r.", ms=5)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set(xlabel="damping ratio", ylabel="life error on held-out FE runs (%)",
              title="Held-out error vs damping ratio")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "surface_validation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
