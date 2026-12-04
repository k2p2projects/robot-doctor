"""All numbers for the Robot Doctor POMDP live here, so every agent uses the same model."""
import numpy as np

# ---- Actions (indices are used everywhere) ----
ACTIONS = ["grip_test", "pose_test", "vision_test", "lift_test",   # 0-3 tests
           "inc_grip", "recal_cam", "rehome",                      # 4-6 repairs
           "return", "technician"]                                 # 7-8 terminal
TESTS, REPAIRS = [0, 1, 2, 3], [4, 5, 6]
RETURN, TECH = 7, 8
TERMINAL = [RETURN, TECH]

TEST_COST = np.array([1.0, 2.0, 1.0, 3.0])
REPAIR_COST = np.array([1.5, 1.0, 4.0])
RETURN_FAULTY_COST = 20.0
TECH_COST = 10.0
H = 8                                   # horizon; forced technician (10) after H actions


def action_costs(kappa=1.0):
    """Immediate cost of each action. kappa scales repair costs only (main experiment)."""
    return np.concatenate([TEST_COST, kappa * REPAIR_COST, [0.0, TECH_COST]])


# ---- Faults ----
FAULTS = ["none", "grip", "cam", "joint"]
REPAIR_OF = {1: 4, 2: 5, 3: 6}          # fault index -> matching repair action (rho)

# Severity sigma in [0,1]: 0 = mildest, 1 = worst. Mapped to physical units:
F_NOM = 20.0                            # nominal grip force (N)
def grip_retained(sig): return 0.8 - 0.4 * sig          # 80% .. 40% of nominal
def cam_bias_cm(sig):   return 1.0 + 2.0 * sig          # 1 .. 3 cm
def joint_off_rad(sig): return np.deg2rad(1.0 + 4.0 * sig)  # 1 .. 5 degrees

# Train severities: outer thirds. Held-out test severities: middle third.
TRAIN_SIGMA = [(0.0, 1 / 3), (2 / 3, 1.0)]
HELDOUT_SIGMA = [(1 / 3, 2 / 3)]

# ---- Observation noise (std dev) ----
NOISE_FORCE = 1.5    # N
NOISE_JOINT = 0.01   # rad
NOISE_VISION = 0.4   # cm

# ---- Observation discretization (bin edges) used by the planner ----
BIN_EDGES = {
    0: np.array([2.0, 6.0, 9.0]),        # force residual (N)   -> 4 bins
    1: np.array([0.015, 0.04, 0.065]),   # joint residual (rad) -> 4 bins
    2: np.array([0.5, 1.5, 2.5]),        # visual residual (cm) -> 4 bins
}
LIFT_OUTCOMES = ["success", "slip", "drop"]                       # lift test -> 3 outcomes
N_OBS = {0: 4, 1: 4, 2: 4, 3: 3}
