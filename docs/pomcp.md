# POMCP implementation

`agents/pomcp.py` provides `reset`, `act`, and `observe`. Shared simulator,
constants, observation bins and evaluation logic are unchanged. `evaluate.py`
registers random and heuristic rollouts at 200 simulations per decision.

Search samples a root particle, copies a RobotEnv initialized to that state,
and calls its step method. Costs include the shared terminal penalty. UCT uses
mean cost minus an exploration bonus; final selection minimizes mean cost.
Each search simulates through the remaining horizon. Trees are rebuilt after
real observations to avoid carrying estimates from a replenished particle set.

## Belief approximation and heuristic

The shared DiscreteModel (K=3) updates the posterior using binned observations.
Root particles are redrawn from it after each real observation. Within a
severity bin, severity is uniform; persistent severity is retained throughout
each simulated trajectory. This replenishment avoids rejection-filter particle
depletion, but is a hybrid model-assisted POMCP, not a simulator-only particle
filter. It shares DP's binned likelihood approximation; it is not calibrated
from training data. No evaluation environment or true evaluation labels enter
the agent. Random and heuristic rollouts have identical root filtering.

The heuristic compares return, technician, and every feasible subset of the
three repairs followed by return. It additionally considers each diagnostic
test followed by that restricted policy. It chooses the lowest expected cost
and replans after each simulated observation. Belief updates use only actions
and observations; the heuristic does not inspect the simulated hidden state.
This restricted lookahead is not Kanchan's full-horizon DP.

## Commands

```
python -m unittest discover -s tests -v
python extension_pomcp.py --budgets 50 200 --seeds 1 --n_test 30 --output results/pomcp_development_sweep.json
python extension_pomcp.py --budgets 50 200 1000 --kappas 0.5 1 2 4 --seeds 5 --n_test 2000
python evaluate.py --kappas 0.5 1 2 4 --seeds 5
```

The shared evaluator's ms metric measures act only, excluding observe and
reset. Report this limitation when comparing compute costs. Five-seed normal
confidence intervals follow the existing evaluator, not a Student t interval.
Development runs are debugging evidence, not final performance claims.
