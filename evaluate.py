"""Runs every agent on the SAME test episodes and reports the proposal's metrics.

Usage: python evaluate.py                                # kappa = 1, 3 seeds
       python evaluate.py --kappas 0.5 1 2 4 --seeds 5
DRQN agents are included automatically for every (kappa, seed) that has a trained
model in models/ (train them with: python -m agents.drqn --all).
"""
import argparse, json, time
import numpy as np
from constants import *
from sim import RobotEnv, make_episodes
from belief import DiscreteModel
from agents.dp import BeliefDP
from agents.pomcp import POMCPAgent
from baselines import RandomAgent, FixedInspection, ExhaustiveTesting, CheapestFirstRepair

try:                                   # DRQN needs PyTorch; skip it cleanly if missing
    from agents.drqn import load_drqn
except ImportError:
    load_drqn = None


def run(agent, episodes, kappa, seed):
    env, rows = RobotEnv(kappa), []
    for i, (f, sig) in enumerate(episodes):
        env.reset(f, sig, np.random.default_rng([seed, i]))   # identical noise for every agent
        agent.reset()
        total, n_act, dt, done = 0.0, 0, 0.0, False
        while not done:
            t0 = time.perf_counter(); a = agent.act(); dt += time.perf_counter() - t0
            obs, c, done = env.step(a)
            agent.observe(a, obs)
            total += c; n_act += 1
        rows.append(dict(cost=total, false_return=(a == RETURN and not env.healthy()),
                         tech=(a == TECH or (env.t >= H and a != RETURN)),
                         actions=n_act, ms=1000 * dt / n_act))
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


# 95% CI with Student's t: with only 3-5 seeds, 1.96 makes the interval too narrow
T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}

def ci95(xs):
    xs = np.asarray(xs)
    if len(xs) < 2:
        return xs.mean(), 0.0
    return xs.mean(), T_CRIT.get(len(xs) - 1, 1.96) * xs.std(ddof=1) / np.sqrt(len(xs))


def make_agents(kappa, seed):
    agents = {
        "Random": RandomAgent(np.random.default_rng(seed)),
        "Fixed inspection": FixedInspection(),
        "Exhaustive testing": ExhaustiveTesting(),
        "Cheapest-first repair": CheapestFirstRepair(),
        "Belief DP (delta=0.01)": BeliefDP(DiscreteModel(kappa=kappa), delta=0.01),
        "POMCP random (200)": POMCPAgent(kappa, seed, simulations=200, rollout="random", exploration=30.0 if kappa == 1.0 else 10.0),
        "POMCP heuristic (200)": POMCPAgent(kappa, seed, simulations=200, rollout="heuristic"),
    }
    if load_drqn is not None:
        for beta, name in ((0.0, "DRQN"), (0.5, "DRQN + aux head")):
            agent = load_drqn(kappa, seed, beta)
            if agent is not None:
                agents[name] = agent
    return agents


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kappas", type=float, nargs="+", default=[1.0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n_test", type=int, default=2000)
    args = ap.parse_args()

    results = {}
    for kappa in args.kappas:
        print(f"\n=== kappa = {kappa} ===")
        per_agent = {}
        for seed in range(args.seeds):
            eps = make_episodes(args.n_test, np.random.default_rng(1000 + seed), heldout_frac=0.5)
            for name, agent in make_agents(kappa, seed).items():
                per_agent.setdefault(name, []).append(run(agent, eps, kappa, seed))
        print(f"{'agent':24s} {'cost (95% CI)':>16s} {'false ret':>9s} {'tech':>6s} {'#act':>5s} {'ms/act':>7s}")
        for name, runs in per_agent.items():
            m, h = ci95([r["cost"] for r in runs])
            avg = {k: np.mean([r[k] for r in runs]) for k in runs[0]}
            print(f"{name:24s} {m:8.3f} ± {h:5.3f} {avg['false_return']:9.3f} {avg['tech']:6.3f} "
                  f"{avg['actions']:5.2f} {avg['ms']:7.3f}")
        results[kappa] = per_agent
    json.dump(results, open("results/main.json", "w"), indent=1)