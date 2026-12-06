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

## Validation and test commands

First check the CLI on a small validation subset (not a performance result):

```bash
python extension_pomcp.py --split validation --budgets 200 --explorations 10 30 100 --seeds 1 --n_episodes 50 --output results/pomcp_validation_pilot.json
```

Then compare candidate exploration coefficients on 1,000 validation episodes
per seed. Validation uses only training-support severities and episode seeds
200000+s and environment seeds 300000+s. These namespaces are distinct from
the shared test evaluator. Every candidate sees the same validation episodes.

```bash
python extension_pomcp.py --split validation --budgets 200 --explorations 10 30 100 --kappas 0.5 1 2 4 --seeds 5 --n_episodes 1000 --output results/pomcp_validation_full.json
```

Select exploration using validation mean recovery cost for each kappa and
rollout; document ties and computational tradeoffs. Freeze these settings
before testing. The following test command is an example for a frozen c=30,
not a recommendation inferred from test performance:

```bash
python extension_pomcp.py --split test --budgets 50 200 1000 --explorations 30 --kappas 1 --seeds 5 --n_episodes 2000 --output results/pomcp_test_kappa1.json
```

Test uses episode seeds 1000+s, environment seeds s and 50% held-out severities,
matching evaluate.py. To isolate simulation budget, hold exploration fixed
across budgets, or disclose a separately validated setting for each budget.
The main evaluate.py still registers c=10 with 200 simulations; update that
registration to the frozen settings before the final integrated comparison.

Each completed seed is saved atomically. Interrupted output has complete=false;
there is no automatic resume. Existing output files are never overwritten:
use a new output name for another run. Source hashes record the exact local
code even for ZIP downloads without Git metadata. One-seed CI is null, not zero.
The --n_test option remains an alias for --n_episodes; split defaults to validation.

The shared evaluator's ms metric measures act only, excluding observe and
reset. Wall time per seed is also recorded. Confidence intervals retain the
shared evaluator's normal approximation, not Student t; align this with any
team evaluator changes before final reporting. Development runs are debugging
evidence, not final performance claims.
