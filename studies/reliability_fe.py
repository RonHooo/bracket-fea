"""FE runs for the fatigue reliability study (studies/reliability.py).

For each design: a Latin hypercube of geometry (inside the drawing tolerances) and component mass, plus
held-out random points to test the response surface. Each FE run is post-processed for a grid of
damping ratios, so damping needs no extra solves. Resumable: finished runs are skipped.

    PYTHONPATH=. .venv/bin/python studies/reliability_fe.py --threads 2
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bracketfea.analysis import design_mesh_settings, run_design
from bracketfea.geometry import BracketParams
from bracketfea.problem import LoadCase
from bracketfea.reliability import Inputs, hot_spot_moments, latin_hypercube

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/reliability"
GEOM = ("t_b", "t_w", "r_f", "d_h")
ZETA_GRID = np.geomspace(0.005, 0.08, 9)      # 0.02 is the 5th point
BOX_SIGMA = 4.0                               # sampled box = nominal +/- 4 sigma
# released design and the next-lightest feasible DOE designs (results/optimization/lightest_feasible.csv)
DOE_IDS = (385, 4, 288, 43)
N_RUNS = {"BRK-001": (48, 12)}                # (training, held-out); other designs use the default
N_DEFAULT = (12, 3)


def designs() -> dict:
    out = {"BRK-001": dict(t_b=10.0, t_w=7.0, r_f=8.0, d_h=10.0)}
    doe = pd.read_csv(ROOT / "results/doe/doe_results.csv")
    doe = doe[doe.split == "doe"].set_index("id")
    for i in DOE_IDS:
        out[f"DOE-{i}"] = {k: float(doe.loc[i, k]) for k in GEOM}
    return out


def xnames(nominal: dict) -> list:
    return [k for k in GEOM if nominal[k] > 0] + ["mass"]


def plan(name: str, nominal: dict, inp: Inputs) -> pd.DataFrame:
    """Nominal point, Latin hypercube training points and uniform random held-out points."""
    names = xnames(nominal)
    mid = np.array([inp.mass_mean if n == "mass" else nominal[n] for n in names])
    half = BOX_SIGMA * inp.sigma_x(names)
    n_train, n_test = N_RUNS.get(name, N_DEFAULT)
    seed = sum(map(ord, name))
    train = latin_hypercube(mid - half, mid + half, n_train, seed)
    test = mid + half * np.random.default_rng(seed + 1).uniform(-1, 1, (n_test, len(names)))
    df = pd.DataFrame(np.vstack([mid, train, test]), columns=names)
    df.insert(0, "split", ["nominal"] + ["train"] * n_train + ["test"] * n_test)
    df.insert(0, "run", range(len(df)))
    df.insert(0, "design", name)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--only", nargs="*", help="design names")
    ap.add_argument("--split", nargs="*", help="run only these splits (nominal, train, test)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "fe_runs.csv"
    done = set()
    if path.exists():
        old = pd.read_csv(path)
        done = set(zip(old.design, old.run))
    inp = Inputs()
    for name, nominal in designs().items():
        if args.only and name not in args.only:
            continue
        ms = design_mesh_settings(BracketParams(**nominal))     # same mesh settings for every run
        pl = plan(name, nominal, inp)
        rng = np.random.default_rng(sum(map(ord, name)) + 2)
        for _, row in pl.iterrows():
            # two extra damping ratios per run, off the grid, to test the fit in the damping direction
            z_off = np.clip(inp.zeta_median * np.exp(Inputs._sln(inp.zeta_cov) * rng.normal(size=2)),
                            ZETA_GRID[0], ZETA_GRID[-1])
            if (name, row.run) in done or (args.split and row.split not in args.split):
                continue
            t0 = time.perf_counter()
            prm = dict(nominal, **{k: float(row[k]) for k in GEOM if k in row.index})
            lc = LoadCase(comp_mass_kg=float(row.mass))
            r = run_design(BracketParams(**prm), lc=lc, ms=ms, threads=args.threads, do_random=False)
            base = dict(design=name, run=int(row.run), split=row.split, **prm, mass=float(row.mass),
                        bracket_mass_kg=r.mass_kg, f1=float(r.freq[0]), f2=float(r.freq[1]),
                        vm_max=r.vm_max, n_nodes=r.mesh.n_nodes)
            rows = []
            for zs, kind in ((ZETA_GRID, "grid"), (z_off, "off")):
                for m in hot_spot_moments(r, lc, zs):
                    rows.append(dict(base, zeta_kind=kind, **m))
            wall = time.perf_counter() - t0
            df = pd.DataFrame(rows).assign(t_wall=wall)
            df.to_csv(path, mode="a", header=not path.exists(), index=False)
            nom = df[(df.zeta_kind == "grid") & np.isclose(df.zeta, 0.02)]
            print(f"{name} run {int(row.run)} ({row.split}): f1 {base['f1']:.1f} Hz, life {nom.life_h.min():.0f} h, "
                  f"{wall:.1f} s", flush=True)


if __name__ == "__main__":
    main()
