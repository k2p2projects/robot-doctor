# Robot Doctor

**CS 5100 Final Project, Fall 2026**
Kanchan Patkar · Ethan Yoo · David Chen

Choosing tests and repairs for a faulty robot arm under partial observability.
Each episode has one hidden fault (weak grip, camera bias, joint offset) or none.
The agent sees only noisy test results and must decide whether to test more,
try a repair, return the robot to service, or call a technician.
We model this as a finite-horizon POMDP (horizon 8) and compare three methods:

| Member | Method |
|---|---|
| Kanchan Patkar | Belief-state dynamic programming |
| Ethan Yoo | POMCP |
| David Chen | Recurrent DQN |

## How to run

Requires Python 3.10+ and NumPy (matplotlib for plots).

```
pip install numpy matplotlib
python sim.py                                      # test-by-fault response table
python belief.py                                   # belief update sanity check
python evaluate.py --kappas 0.5 1 2 4 --seeds 5    # main experiment
python extension_dp.py                             # grid-resolution and horizon extension
```

## Files

| File | What it does |
|---|---|
| `constants.py` | Costs, fault parameters, noise levels |
| `sim.py` | Simulator: hidden fault, noisy test readings, costs |
| `belief.py` | Discrete planning model and Bayes belief update |
| `agents/dp.py` | Belief-state dynamic programming agent |
| `baselines.py` | Four baselines: random, fixed inspection, exhaustive testing, cheapest-first repair |
| `evaluate.py` | Runs every agent on the same test episodes and reports metrics |
| `extension_dp.py` | Belief-grid
