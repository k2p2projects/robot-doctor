"""Discrete planning model and Bayes belief update (Eq. 3).

The planner cannot handle continuous severity or continuous readings, so:
  * severity is split into K bins per fault  -> finite state set S
  * each residual reading is mapped to a bin -> finite observation set O_a
"""
import math
import numpy as np
from constants import *
from sim import residual_mean, lift_probs, NOISE


def norm_cdf(x, mu, sd):
    return 0.5 * (1.0 + math.erf((x - mu) / (sd * math.sqrt(2.0))))


def discretize(a, obs):
    """Continuous reading -> bin index (lift outcomes are already discrete)."""
    return int(obs) if a == 3 else int(np.searchsorted(BIN_EDGES[a], obs))


class DiscreteModel:
    def __init__(self, K=3, kappa=1.0, n_quad=11):
        # States: (none) plus (fault, severity bin, repaired) for each real fault.
        self.states = [(0, None, 0)] + [(f, k, r) for f in (1, 2, 3)
                                        for k in range(K) for r in (0, 1)]
        self.n, self.K = len(self.states), K
        self.cost = action_costs(kappa)
        idx = {s: i for i, s in enumerate(self.states)}

        # Which states are 'still faulty' (returning there costs 20).
        self.faulty = np.array([1.0 if (f != 0 and r == 0) else 0.0
                                for f, k, r in self.states])

        # T[a]: transition matrix, T[a][s', s] = P(s' | s, a). Only repairs change state.
        self.T = {a: np.eye(self.n) for a in range(len(ACTIONS))}
        for a in REPAIRS:
            M = np.zeros((self.n, self.n))
            for i, (f, k, r) in enumerate(self.states):
                j = idx[(f, k, 1)] if REPAIR_OF.get(f) == a else i
                M[j, i] = 1.0
            self.T[a] = M

        # Z[a][o, s'] = P(o | s', a) for tests, averaging over severities inside each bin.
        self.Z = {}
        for a in TESTS:
            Z = np.zeros((N_OBS[a], self.n))
            for i, (f, k, r) in enumerate(self.states):
                sigs = [0.0] if f == 0 else (k + (np.arange(n_quad) + 0.5) / n_quad) / K
                for sig in sigs:
                    if a == 3:
                        Z[:, i] += lift_probs(f, sig, r)
                    else:
                        mu, sd = residual_mean(a, f, sig, r), NOISE[a]
                        edges = [-np.inf, *BIN_EDGES[a], np.inf]
                        Z[:, i] += [norm_cdf(edges[j + 1], mu, sd) - norm_cdf(edges[j], mu, sd)
                                    for j in range(N_OBS[a])]
                Z[:, i] /= len(sigs)
            self.Z[a] = Z

        # Uniform prior over faults (1/4 each), spread evenly over severity bins, r = 0.
        b0 = np.zeros(self.n)
        for i, (f, k, r) in enumerate(self.states):
            if r == 0:
                b0[i] = 0.25 if f == 0 else 0.25 / K
        self.b0 = b0

    def predict(self, b, a):
        """sum_s T(s'|s,a) b(s)"""
        return self.T[a] @ b

    def obs_probs(self, b, a):
        """P(o | b, a) for every o of a test action."""
        return self.Z[a] @ self.predict(b, a)

    def update(self, b, a, o=None):
        """Eq. (3): b'(s') ∝ Z(o|s',a) * sum_s T(s'|s,a) b(s). Repairs have no observation."""
        bp = self.predict(b, a)
        if o is None:
            return bp
        bp = self.Z[a][o] * bp
        return bp / bp.sum()

    def fault_marginal(self, b):
        """P(f) for f in none/grip/cam/joint (summing out severity and repair flag)."""
        p = np.zeros(4)
        for i, (f, k, r) in enumerate(self.states):
            p[f] += b[i]
        return p

    def p_faulty(self, b):
        return float(self.faulty @ b)


if __name__ == "__main__":
    m = DiscreteModel()
    print("states:", m.n)
    b = m.b0
    print("prior P(f):            ", m.fault_marginal(b).round(3))
    b = m.update(b, 0, discretize(0, 8.0))        # big force residual
    print("after force=8N P(f):   ", m.fault_marginal(b).round(3))
    b = m.update(b, 4)                             # increase grip force
    print("after inc_grip P(faulty):", round(m.p_faulty(b), 3))
