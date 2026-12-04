"""Belief-state dynamic programming (Kanchan).

V_h(b) = min_a [ C(b,a) + sum_o P(o|b,a) V_{h-1}(b^{a,o}) ],   V_0(b) = 10      (Eq. 4)

Memoization: values are cached under a key made by rounding b to a grid of width delta.
A coarser grid -> fewer distinct keys -> faster, but nearby beliefs share one value.
"""
import time
import numpy as np
from constants import *
from belief import DiscreteModel, discretize


class BeliefDP:
    def __init__(self, model, delta=0.01, plan_horizon=None, leaf_value=TECH_COST):
        self.m, self.delta = model, delta
        self.plan_horizon = plan_horizon      # None = plan to the end of the episode
        self.leaf_value = leaf_value          # value assumed at a truncated leaf
        self.memo = {}

    # ---- expected immediate cost C(b, a) ----
    def C(self, b, a):
        if a == RETURN:
            return RETURN_FAULTY_COST * self.m.p_faulty(b)
        return self.m.cost[a]

    def key(self, b, h):
        return (h, tuple(np.round(b / self.delta).astype(np.int32)))

    # ---- Bellman backup with memoization ----
    def V(self, b, h, depth_left):
        """h = actions left in the episode, depth_left = actions left to look ahead."""
        if h == 0:
            return TECH_COST, TECH                    # forced technician
        if depth_left == 0:
            return self.leaf_value, TECH              # truncated planning horizon
        k = (self.key(b, h), depth_left)
        if k in self.memo:
            return self.memo[k]

        best_q, best_a = np.inf, None
        for a in range(len(ACTIONS)):
            q = self.C(b, a)
            if a in TESTS:
                probs = self.m.obs_probs(b, a)
                for o, p in enumerate(probs):
                    if p > 1e-9:
                        q += p * self.V(self.m.update(b, a, o), h - 1, depth_left - 1)[0]
            elif a in REPAIRS:
                q += self.V(self.m.update(b, a), h - 1, depth_left - 1)[0]
            # RETURN / TECH end the episode: no future term
            if q < best_q - 1e-12:
                best_q, best_a = q, a
        self.memo[k] = (best_q, best_a)
        return best_q, best_a

    # ---- agent interface used by evaluate.py ----
    def reset(self):
        self.b, self.t = self.m.b0.copy(), 0

    def act(self):
        h = H - self.t
        d = h if self.plan_horizon is None else min(h, self.plan_horizon)
        return self.V(self.b, h, d)[1]

    def observe(self, a, obs):
        o = None if obs is None else discretize(a, obs)
        self.b = self.m.update(self.b, a, o)
        self.t += 1


if __name__ == "__main__":
    for delta in [0.1, 0.05, 0.02, 0.01]:
        agent = BeliefDP(DiscreteModel(), delta=delta)
        t0 = time.time()
        v, a = agent.V(agent.m.b0, H, H)
        print(f"delta={delta:5}: V8(b0)={v:.3f}  first action={ACTIONS[a]:11s} "
              f"memo={len(agent.memo):7d}  time={time.time() - t0:.1f}s")
