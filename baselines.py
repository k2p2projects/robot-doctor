"""Baselines from the proposal. Each follows the same interface: reset(), act(), observe(a, obs)."""
import numpy as np
from constants import *
from belief import discretize

TEST_FOR_REPAIR = {4: 0, 5: 2, 6: 1}     # repair -> the residual test that checks its fault
REPAIR_FOR_TEST = {0: 4, 2: 5, 1: 6}


class RandomAgent:
    def __init__(self, rng): self.rng = rng
    def reset(self): pass
    def act(self): return int(self.rng.integers(len(ACTIONS)))
    def observe(self, a, obs): pass


class ScriptAgent:
    """Runs a fixed script; subclasses decide what to append after each observation."""
    def reset(self): self.queue, self.done_tests = list(self.start()), []
    def act(self): return self.queue.pop(0) if self.queue else RETURN
    def observe(self, a, obs): self.react(a, obs)
    def react(self, a, obs): pass


class FixedInspection(ScriptAgent):
    """Test in a fixed order (cheap first); on the first abnormal reading, repair it and return."""
    def start(self): return [2, 0, 1]                    # vision, grip, pose
    def react(self, a, obs):
        if a in (0, 1, 2) and discretize(a, obs) >= 1:
            self.queue = [REPAIR_FOR_TEST[a], RETURN]


class ExhaustiveTesting(ScriptAgent):
    """Run every test, then repair every fault that looked abnormal, then return."""
    def start(self): self.flagged = []; return [0, 1, 2, 3]
    def react(self, a, obs):
        if a in (0, 1, 2) and discretize(a, obs) >= 1:
            self.flagged.append(REPAIR_FOR_TEST[a])
        if a == 3:
            self.queue = self.flagged + [RETURN]


class CheapestFirstRepair(ScriptAgent):
    """Try repairs from cheapest to most expensive, checking with a lift after each."""
    def start(self): return [5, 3]                       # recal_cam, lift
    def react(self, a, obs):
        if a == 3:
            if obs == 0:                                 # lift succeeded -> return
                self.queue = [RETURN]
            elif self.queue == []:
                self.queue = self.next_repairs.pop(0) if self.next_repairs else [TECH]
    def reset(self):
        super().reset()
        self.next_repairs = [[4, 3], [6, RETURN]]        # inc_grip+lift, then rehome+return
