"""Compare rollout policies using the shared evaluation episodes and run()."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from agents.pomcp import POMCPAgent
from evaluate import run, ci95
from sim import make_episodes


def git_commit():
    """Return revision metadata when available, including outside Git checkouts."""
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budgets', type=int, nargs='+', default=[50, 200, 1000])
    ap.add_argument('--kappas', type=float, nargs='+', default=[1.])
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--n_test', type=int, default=2000)
    ap.add_argument('--particles', type=int, default=500)
    ap.add_argument('--output', default='results/extension_pomcp.json')
    args = ap.parse_args()
    if args.seeds < 1 or args.n_test < 1: ap.error('seeds and n_test must be positive')
    commit = git_commit()
    rows = []
    for kappa in args.kappas:
        for budget in args.budgets:
            for mode in ['random', 'heuristic']:
                runs = []
                for seed in range(args.seeds):
                    episodes = make_episodes(args.n_test, np.random.default_rng(1000+seed), .5)
                    agent = POMCPAgent(kappa, seed, budget, args.particles, mode)
                    runs.append(run(agent, episodes, kappa, seed))
                mean, half = ci95([r['cost'] for r in runs])
                rows.append(dict(kappa=kappa, simulations=budget, rollout=mode,
                                 mean_cost=float(mean), ci95_normal_halfwidth=float(half), runs=runs))
                print(f'{kappa=} {budget=} {mode}: {mean:.3f} +/- {half:.3f}', flush=True)
                path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
                data = dict(settings=vars(args), commit=commit,
                    note='Working tree may contain uncommitted changes; ms measures act only, as in evaluate.py.',
                    results=rows)
                path.write_text(json.dumps(data, indent=2))

if __name__ == '__main__': main()
