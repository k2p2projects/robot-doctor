import unittest
import numpy as np
from agents.pomcp import POMCPAgent
from constants import H, RETURN, TECH
from sim import RobotEnv

class TestPOMCP(unittest.TestCase):
    def test_known_health_and_fault(self):
        a = POMCPAgent(simulations=20)
        a.b[:] = 0; a.b[0] = 1; a._replenish()
        self.assertEqual(a.act(), RETURN)
        self.assertEqual(a._heuristic(a.b, 1), RETURN)
        a.b[:] = 0
        i = a.model.states.index((3, 1, 0)); a.b[i] = 1
        self.assertEqual(a._heuristic(a.b, 1), TECH)
        self.assertEqual(a._heuristic(a.b, 2), 6)

    def test_observation_repair_reset(self):
        a = POMCPAgent(simulations=20)
        a.observe(0, 10.)
        self.assertGreater(a.model.fault_marginal(a.b)[1], .99)
        a.observe(4, None)
        self.assertLess(a.model.p_faulty(a.b), .01)
        a.reset()
        np.testing.assert_allclose(a.b, a.model.b0)
        self.assertEqual(a.t, 0)

    def test_final_step_cost(self):
        a = POMCPAgent(simulations=20)
        e = RobotEnv(); e.reset(0, 0., np.random.default_rng(0)); e.t = H-1
        # Force a diagnostic action at the last step: test 0 + forced technician.
        a._heuristic = lambda b, h: 0
        a.rollout = 'heuristic'
        self.assertEqual(a._rollout(e, a.b), 11.)

    def test_reproducibility_and_external_rng(self):
        for mode in ['random', 'heuristic']:
            a = POMCPAgent(seed=7, simulations=20, rollout=mode)
            b = POMCPAgent(seed=7, simulations=20, rollout=mode)
            e = RobotEnv(); e.reset(2, .5, np.random.default_rng(20))
            before = repr(e.rng.bit_generator.state)
            self.assertEqual(a.act(), b.act())
            self.assertEqual(before, repr(e.rng.bit_generator.state))
            self.assertEqual((e.f, e.sig, e.r, e.t), (2, .5, 0, 0))

if __name__ == '__main__': unittest.main()
