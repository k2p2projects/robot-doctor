"""Statistical simulator of a faulty robot arm (the 'true world').

Hidden state s = (f, sigma, r): fault index, severity in [0,1], repaired flag.
The agent never sees s; it only sees the observations returned by step().
"""
import numpy as np
from constants import *


def fault_active(f, r):
    """The robot misbehaves only if there is a fault AND it has not been repaired."""
    return f != 0 and r == 0


def residual_mean(test, f, sig, r):
    """Mean reading of a residual test. Each test reacts only to its own fault."""
    if not fault_active(f, r):
        return 0.0
    if test == 0 and f == 1: return F_NOM * (1.0 - grip_retained(sig))   # 4..12 N
    if test == 1 and f == 3: return joint_off_rad(sig)                    # 0.017..0.087 rad
    if test == 2 and f == 2: return cam_bias_cm(sig)                      # 1..3 cm
    return 0.0


def lift_probs(f, sig, r):
    """P(success, slip, drop) of the slow light-object lift."""
    if not fault_active(f, r):
        return np.array([0.90, 0.05, 0.05])          # healthy robots still fail 10%
    if f == 1:   p, split = 0.75 - 0.6 * sig, (0.8, 0.2)   # weak grip -> mostly slips
    elif f == 2: p, split = 0.65 - 0.5 * sig, (0.2, 0.8)   # camera bias -> mostly drops
    else:        p, split = 0.75 - 0.6 * sig, (0.5, 0.5)   # joint offset -> both
    rest = 1.0 - p
    return np.array([p, rest * split[0], rest * split[1]])


NOISE = {0: NOISE_FORCE, 1: NOISE_JOINT, 2: NOISE_VISION}


class RobotEnv:
    def __init__(self, kappa=1.0):
        self.cost = action_costs(kappa)

    def reset(self, f, sig, rng):
        """Start an episode with a given hidden fault/severity and its own noise RNG."""
        self.f, self.sig, self.r, self.t, self.rng = f, sig, 0, 0, rng
        return None

    def healthy(self):
        return not fault_active(self.f, self.r)

    def step(self, a):
        """Returns (observation, cost, done). observation is a float, a lift index, or None."""
        cost, obs, done = self.cost[a], None, False
        if a in TESTS[:3]:
            obs = self.rng.normal(residual_mean(a, self.f, self.sig, self.r), NOISE[a])
        elif a == 3:
            obs = int(self.rng.choice(3, p=lift_probs(self.f, self.sig, self.r)))
        elif a in REPAIRS:
            if REPAIR_OF.get(self.f) == a:     # Eq. (1): only the matching repair fixes it
                self.r = 1
        elif a == RETURN:
            cost, done = (0.0 if self.healthy() else RETURN_FAULTY_COST), True
        elif a == TECH:
            done = True
        self.t += 1
        if not done and self.t >= H:           # out of budget -> forced technician
            cost, done = cost + TECH_COST, True
        return obs, cost, done


def make_episodes(n, rng, heldout_frac=0.0):
    """List of (fault, severity). Uniform fault prior; severities from train or held-out range."""
    eps = []
    for i in range(n):
        f = int(rng.integers(4))
        ranges = HELDOUT_SIGMA if rng.random() < heldout_frac else TRAIN_SIGMA
        lo, hi = ranges[rng.integers(len(ranges))]
        eps.append((f, float(rng.uniform(lo, hi)) if f != 0 else 0.0))
    return eps


if __name__ == "__main__":
    # Pilot "test-by-fault response table" (Risks section of the proposal)
    rng, env = np.random.default_rng(0), RobotEnv()
    print(f"{'fault':6s} {'force N':>8s} {'joint rad':>10s} {'vision cm':>10s}   lift success/slip/drop")
    for f in range(4):
        rows = {a: [] for a in range(4)}
        for _ in range(2000):
            env.reset(f, rng.uniform(0, 1) if f else 0.0, rng)
            for a in range(4):
                rows[a].append(env.step(a)[0]); env.t = 0
        lift = np.bincount(rows[3], minlength=3) / len(rows[3])
        print(f"{FAULTS[f]:6s} {np.mean(rows[0]):8.2f} {np.mean(rows[1]):10.3f} "
              f"{np.mean(rows[2]):10.2f}   {lift.round(2)}")
