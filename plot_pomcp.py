import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
FIGURES.mkdir(exist_ok=True)


def load_rows(filename):
    path = RESULTS / filename
    with path.open() as f:
        data = json.load(f)

    if not data.get("complete"):
        raise ValueError(f"Incomplete experiment: {filename}")
    if data["settings"]["split"] != "test":
        raise ValueError(f"Expected test results: {filename}")

    for row in data["results"]:
        if len(row["runs"]) != 5:
            raise ValueError(f"Expected five seeds: {filename}")
    return data["results"]


def summary(row, metric):
    values = np.array([run[metric] for run in row["runs"]])
    mean = values.mean()
    # Matches the current experiment runner's normal approximation.
    half = 1.96 * values.std(ddof=1) / np.sqrt(len(values))
    return mean, half


def draw(ax, rows, x_key, metric, label, color):
    rows = sorted(rows, key=lambda row: row[x_key])
    x = [row[x_key] for row in rows]
    stats = [summary(row, metric) for row in rows]
    ax.errorbar(
        x,
        [mean for mean, half in stats],
        yerr=[half for mean, half in stats],
        marker="o",
        capsize=4,
        linewidth=1.8,
        label=label,
        color=color,
    )


def save(fig, name, caption):
    fig.text(0.5, 0.015, caption, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for suffix in ("png", "pdf"):
        fig.savefig(
            FIGURES / f"{name}.{suffix}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(fig)
    print(f"Saved: results/figures/{name}.png and .pdf")


plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

heuristic_main = load_rows("pomcp_test_heuristic.json")
random_main = (
    load_rows("pomcp_test_random_c10.json")
    + load_rows("pomcp_test_random_c30.json")
)

random_budget = load_rows("pomcp_budget_random.json")
heuristic_budget = load_rows("pomcp_budget_heuristic.json") + [
    row for row in heuristic_main if row["kappa"] == 1.0
]

# Main experiment: validation-selected exploration coefficients.
fig, ax = plt.subplots(figsize=(7, 4.6))
draw(ax, random_main, "kappa", "cost", "Random rollout", "#D55E00")
draw(ax, heuristic_main, "kappa", "cost", "Heuristic rollout", "#0072B2")
ax.axhline(10, color="gray", linestyle=":", label="Immediate technician")
ax.set(
    xlabel="Repair-cost multiplier",
    ylabel="Mean recovery cost",
    title="POMCP recovery cost: 200 simulations per decision",
    xticks=[0.5, 1, 2, 4],
)
ax.grid(alpha=0.2)
ax.legend()
save(
    fig,
    "pomcp_cost_by_kappa",
    "5 seeds × 2,000 episodes; error bars: normal 95% CI across seed means.\n"
    "Heuristic c=10; random c=30 at kappa=1, otherwise c=10.",
)

# Extension: identical exploration coefficient for both rollout policies.
for metric, ylabel, title, filename in [
    (
        "cost",
        "Mean recovery cost",
        "Simulation budget and recovery cost",
        "pomcp_cost_by_budget",
    ),
    (
        "ms",
        "Mean decision time (ms/action)",
        "Simulation budget and decision time",
        "pomcp_time_by_budget",
    ),
]:
    fig, ax = plt.subplots(figsize=(7, 4.6))
    draw(ax, random_budget, "simulations", metric,
         "Random rollout", "#D55E00")
    draw(ax, heuristic_budget, "simulations", metric,
         "Heuristic rollout", "#0072B2")
    if metric == "cost":
        ax.axhline(10, color="gray", linestyle=":",
                   label="Immediate technician")
    ax.set(
        xlabel="Simulations per decision",
        ylabel=ylabel,
        title=title,
        xticks=[50, 200, 1000],
    )
    ax.grid(alpha=0.2)
    ax.legend()
    save(
        fig,
        filename,
        "Repair-cost multiplier=1; c=10; 5 seeds × 2,000 episodes.\n"
        "Normal 95% CI across seed means; timing measures act() only.",
    )