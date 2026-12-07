"""Validate POMCP settings or evaluate a frozen configuration with shared run()."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from agents.pomcp import POMCPAgent
from evaluate import run, ci95
from sim import make_episodes


def git_commit():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=['validation', 'test'], default='validation')
    ap.add_argument('--budgets', type=int, nargs='+', default=[200])
    ap.add_argument('--explorations', type=float, nargs='+', default=[10.])
    ap.add_argument('--rollouts', choices=['random', 'heuristic'], nargs='+',
                    default=['random', 'heuristic'])
    ap.add_argument('--kappas', type=float, nargs='+', default=[1.])
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--n_episodes', '--n_test', dest='n_episodes', type=int,
                    help='Per seed; default 1000 validation or 2000 test. --n_test is a legacy alias.')
    ap.add_argument('--particles', type=int, default=500)
    ap.add_argument('--output')
    args = ap.parse_args()
    if args.n_episodes is None:
        args.n_episodes = 1000 if args.split == 'validation' else 2000
    if args.output is None:
        args.output = f'results/pomcp_{args.split}.json'
    if args.seeds < 1 or args.n_episodes < 1 or args.particles < 1:
        ap.error('seeds, n_episodes and particles must be positive')
    if any(b < 9 for b in args.budgets):
        ap.error('budgets must be at least 9')
    if any(not np.isfinite(x) or x < 0 for x in args.explorations + args.kappas):
        ap.error('explorations and kappas must be finite and nonnegative')
    path = Path(args.output)
    if path.exists():
        ap.error(f'{path} already exists; choose a new --output to preserve previous results')
    path.parent.mkdir(parents=True, exist_ok=True)
    # Validation has disjoint seed namespaces and uses only training-support severities.
    # Test exactly retains evaluate.py's episode and environment seed conventions.
    episode_base, noise_base = (200000, 300000) if args.split == 'validation' else (1000, 0)
    heldout_frac = 0. if args.split == 'validation' else .5
    root = Path(__file__).resolve().parent
    sources = ['agents/pomcp.py', 'extension_pomcp.py', 'evaluate.py',
               'sim.py', 'constants.py', 'belief.py']
    data = dict(settings=vars(args), commit=git_commit(),
                source_sha256={name: hashlib.sha256((root/name).read_bytes()).hexdigest()
                               for name in sources},
                episode_seed_base=episode_base, environment_seed_base=noise_base,
                heldout_frac=heldout_frac, complete=False,
                note='ms measures act only. CI uses shared normal approximation across seed means; '
                     'null for one seed. Validation is for tuning; test is for frozen settings.',
                results=[])

    def save():
        temp = path.with_suffix(path.suffix + '.tmp')
        temp.write_text(json.dumps(data, indent=2, allow_nan=False))
        temp.replace(path)

    save()
    configs = list(itertools.product(args.kappas, args.budgets,
                                    args.explorations, dict.fromkeys(args.rollouts)))
    for index, (kappa, budget, exploration, mode) in enumerate(configs, 1):
        row = dict(kappa=kappa, simulations=budget, exploration=exploration,
                   rollout=mode, runs=[], mean_cost=None, ci95_normal_halfwidth=None)
        data['results'].append(row)
        for seed in range(args.seeds):
            print(f'[{index}/{len(configs)}] {args.split} kappa={kappa} budget={budget} '
                  f'c={exploration} {mode}, seed {seed+1}/{args.seeds}: running', flush=True)
            episodes = make_episodes(args.n_episodes,
                                     np.random.default_rng(episode_base+seed), heldout_frac)
            agent = POMCPAgent(kappa, seed, budget, args.particles, mode,
                               exploration=exploration)
            start = time.perf_counter()
            metrics = run(agent, episodes, kappa, noise_base+seed)
            row['runs'].append(dict(seed=seed, elapsed_seconds=time.perf_counter()-start,
                                    **metrics))
            mean, half = ci95([r['cost'] for r in row['runs']])
            row['mean_cost'] = float(mean)
            row['ci95_normal_halfwidth'] = float(half) if len(row['runs']) > 1 else None
            save()
            print(f"  cost={metrics['cost']:.3f}, false_return={metrics['false_return']:.3f}, "
                  f"tech={metrics['tech']:.3f}, ms/act={metrics['ms']:.2f}", flush=True)
    data['complete'] = True
    save()
    print(f'Saved {path}', flush=True)


if __name__ == '__main__':
    main()
