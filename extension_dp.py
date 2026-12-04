"""Kanchan's extension: belief-grid resolution and planning horizon vs. cost and computation.

Usage:  python extension_dp.py                 # 3 seeds x 1000 test episodes
        python extension_dp.py --seeds 5 --n_test 2000
Outputs: results/extension_dp.csv and results/extension_dp.png
"""
import argparse, csv, os, time
import numpy as np
from constants import *
from sim import make_episodes
from belief import DiscreteModel
from agents.dp import BeliefDP
from evaluate import run, ci95

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--n_test", type=int, default=1000)
ap.add_argument("--kappa", type=float, default=1.0)
args = ap.parse_args()

# (sweep name, delta, planning horizon). Grid sweep plans to the end; horizon sweep uses delta=0.01.
configs = [("grid", d, None) for d in [0.2, 0.1, 0.05, 0.02, 0.01]] + \
          [("horizon", 0.01, h) for h in [1, 2, 3, 4, 6, 8]]

rows = []
for sweep, delta, horizon in configs:
    costs, solve_s, memo, ms = [], [], [], []
    for seed in range(args.seeds):
        eps = make_episodes(args.n_test, np.random.default_rng(1000 + seed), heldout_frac=0.5)
        agent = BeliefDP(DiscreteModel(kappa=args.kappa), delta=delta, plan_horizon=horizon)
        t0 = time.perf_counter()
        agent.V(agent.m.b0, H, H if horizon is None else min(H, horizon))   # offline solve from b0
        solve_s.append(time.perf_counter() - t0)
        r = run(agent, eps, args.kappa, seed)
        costs.append(r["cost"]); ms.append(r["ms"]); memo.append(len(agent.memo))
    m, h = ci95(costs)
    row = dict(sweep=sweep, delta=delta, horizon=horizon or H, cost=m, ci=h,
               solve_s=np.mean(solve_s), memo=int(np.mean(memo)), ms_per_act=np.mean(ms))
    rows.append(row)
    print(f"{sweep:8s} delta={delta:<5} horizon={row['horizon']}  cost={m:.3f} ± {h:.3f}  "
          f"solve={row['solve_s']:.1f}s  memo={row['memo']}  ms/act={row['ms_per_act']:.2f}")

os.makedirs("results", exist_ok=True)
with open("results/extension_dp.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

try:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    g = [r for r in rows if r["sweep"] == "grid"]
    ax[0].errorbar([r["solve_s"] for r in g], [r["cost"] for r in g],
                   yerr=[r["ci"] for r in g], marker="o", capsize=3)
    for r in g: ax[0].annotate(f"δ={r['delta']}", (r["solve_s"], r["cost"]),
                               textcoords="offset points", xytext=(5, 5))
    ax[0].set(xlabel="offline solve time (s)", ylabel="mean test cost",
              title="Belief-grid resolution")
    hz = [r for r in rows if r["sweep"] == "horizon"]
    ax[1].errorbar([r["horizon"] for r in hz], [r["cost"] for r in hz],
                   yerr=[r["ci"] for r in hz], marker="o", capsize=3)
    ax[1].set(xlabel="planning horizon (steps looked ahead)", ylabel="mean test cost",
              title="Planning horizon (δ = 0.01)")
    fig.tight_layout(); fig.savefig("results/extension_dp.png", dpi=150)
    print("saved results/extension_dp.png")
except ImportError:
    print("matplotlib not installed: pip install matplotlib  (CSV was still saved)")
