"""POMCP with shared simulator transitions and binned observations.

Root particles are replenished from the shared DiscreteModel posterior. This is
an explicit K-bin severity approximation, not a learned model. Conditional on
a bin we sample severity uniformly, as in DiscreteModel's quadrature. Rollout
beliefs use the same approximation and never receive simulated hidden labels.
"""
import copy
import numpy as np
from constants import ACTIONS, TESTS, REPAIRS, RETURN, TECH, H, REPAIR_OF
from sim import RobotEnv
from belief import DiscreteModel, discretize


class Node:
    def __init__(self):
        self.n = 0
        self.visits = np.zeros(len(ACTIONS), dtype=int)
        self.costs = np.zeros(len(ACTIONS))
        self.children = {}


class POMCPAgent:
    def __init__(self, kappa=1., seed=0, simulations=200, particles=500,
                 rollout='random', exploration=10., K=3):
        if rollout not in ('random', 'heuristic'):
            raise ValueError('rollout must be random or heuristic')
        if simulations < len(ACTIONS) or particles < 1 or exploration < 0:
            raise ValueError('Need at least 9 simulations, positive particles and nonnegative exploration')
        self.simulations, self.n_particles = int(simulations), int(particles)
        self.rollout, self.exploration = rollout, exploration
        streams = np.random.SeedSequence(seed).spawn(2)
        self.rng = np.random.default_rng(streams[0])
        self.model_rng = np.random.default_rng(streams[1])
        self.model = DiscreteModel(K=K, kappa=kappa)
        self.template = RobotEnv(kappa)
        self.reset()

    def reset(self):
        self.t, self.ended = 0, False
        self.root = Node()
        self.b = self.model.b0.copy()
        self._replenish()

    def _replenish(self):
        indices = self.rng.choice(self.model.n, self.n_particles, p=self.b)
        self.particles = []
        for i in indices:
            f, k, r = self.model.states[i]
            sig = (k + self.rng.random()) / self.model.K if f else 0.
            self.particles.append((f, sig, r))

    @staticmethod
    def _key(a, obs):
        return discretize(a, obs) if a in TESTS else None

    def act(self):
        if self.ended:
            raise RuntimeError('Episode ended; call reset before act')
        for _ in range(self.simulations):
            f, sig, r = self.particles[int(self.rng.integers(len(self.particles)))]
            env = copy.copy(self.template)
            env.reset(f, sig, self.model_rng)
            env.r, env.t = r, self.t
            self._simulate(env, self.root, self.b)
        # Exploration bonus is only used during search, not final action selection.
        valid = np.flatnonzero(self.root.visits)
        return int(valid[np.argmin(self.root.costs[valid])])

    def _simulate(self, env, node, belief):
        unvisited = np.flatnonzero(node.visits == 0)
        if len(unvisited):
            a = int(self.rng.choice(unvisited))
        else:
            bonus = self.exploration * np.sqrt(np.log(node.n) / node.visits)
            a = int(np.argmin(node.costs - bonus))
        nxt = copy.copy(env)
        obs, cost, done = nxt.step(a)
        if not done:
            key = (a, self._key(a, obs))
            bp = self.model.update(belief, a, key[1]) if self.rollout == 'heuristic' else belief
            if key not in node.children:
                node.children[key] = Node()
                cost += self._rollout(nxt, bp)
            else:
                cost += self._simulate(nxt, node.children[key], bp)
        node.n += 1
        node.visits[a] += 1
        node.costs[a] += (cost - node.costs[a]) / node.visits[a]
        return cost

    def _finish(self, b, h):
        """Cost of an observation-free repair sequence followed by return, or tech.

        Exact for this restricted policy family: repairs are deterministic,
        persistent and cannot damage the robot. This is not full belief DP.
        """
        faulty = self.model.p_faulty(b)
        options = [(20. * faulty, RETURN), (10., TECH)]
        active = np.array([sum(b[i] for i, (f, _, r) in enumerate(self.model.states)
                               if f == j and r == 0) for j in (1, 2, 3)])
        for mask in range(1, 8):
            fs = [f for f in (1, 2, 3) if mask & (1 << (f-1))]
            if len(fs) + 1 > h:
                continue
            actions = [REPAIR_OF[f] for f in fs]
            cost = sum(self.model.cost[a] for a in actions) + 20. * max(0., faulty - active[np.array(fs)-1].sum())
            options.append((cost, min(actions, key=lambda a: (self.model.cost[a], a))))
        return min(options)

    def _heuristic(self, b, h):
        """One diagnostic test followed by the restricted repair/termination policy."""
        best_cost, best_a = self._finish(b, h)
        if h >= 2:
            for a in TESTS:
                q = self.model.cost[a]
                for o, p in enumerate(self.model.obs_probs(b, a)):
                    if p > 1e-12:
                        q += p * self._finish(self.model.update(b, a, o), h-1)[0]
                if q < best_cost - 1e-12:
                    best_cost, best_a = q, a
        return int(best_a)

    def _rollout(self, env, belief):
        total = 0.
        while env.t < H:
            a = (int(self.rng.integers(len(ACTIONS))) if self.rollout == 'random'
                 else self._heuristic(belief, H-env.t))
            obs, cost, done = env.step(a)
            total += cost  # Includes forced technician exactly once, inside step().
            if done:
                break
            if self.rollout == 'heuristic':
                belief = self.model.update(belief, a, self._key(a, obs))
        return total

    def observe(self, a, obs):
        key = (a, self._key(a, obs))
        self.t += 1
        self.ended = a in (RETURN, TECH) or self.t >= H
        if not self.ended:
            self.b = self.model.update(self.b, a, key[1])
            self._replenish()
        # Fresh search avoids mixing stale finite-particle estimates after replenishment.
        self.root = Node()
