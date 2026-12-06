"""從 results/main.json 畫出兩張簡報用的圖（先執行 evaluate.py 產生 main.json）。

    python plot_results.py
產出：results/fig_kappa_sweep.png、results/fig_false_return_gap.png
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}
# 每個方法固定一個顏色；baseline 用灰色，只畫最好的一個以免太亂
SHOW = {"Fixed inspection": ("#8c8c8c", "--"),
        "Belief DP (delta=0.01)": ("#e76f51", "-"),
        "DRQN + aux head": ("#2a9d8f", "-")}
LABEL = {"Belief DP (delta=0.01)": "Belief DP", "DRQN + aux head": "DRQN + aux head",
         "Fixed inspection": "Fixed inspection (best baseline)"}


def mean_ci(xs):
    xs = np.asarray(xs, float)
    if len(xs) < 2:
        return xs.mean(), 0.0
    return xs.mean(), T_CRIT.get(len(xs) - 1, 1.96) * xs.std(ddof=1) / np.sqrt(len(xs))


data = json.load(open("results/main.json"))
kappas = sorted(data, key=float)
k = np.array([float(x) for x in kappas])

# 圖 1：κ 掃描（Test or Treat 的核心圖）
fig, ax = plt.subplots(figsize=(7, 4.2))
for name, (color, ls) in SHOW.items():
    pts = [mean_ci([r["cost"] for r in data[x][name]]) for x in kappas if name in data[x]]
    if len(pts) != len(kappas):
        continue
    mu, ci = map(np.array, zip(*pts))
    ax.plot(k, mu, ls, marker="o", color=color, label=LABEL[name], lw=2)
    ax.fill_between(k, mu - ci, mu + ci, color=color, alpha=0.15)
ax.set_xscale("log", base=2)
ax.set_xticks(k, [x for x in kappas])
ax.set_xlabel("Repair cost multiplier κ (tests fixed)")
ax.set_ylabel("Total recovery cost (lower is better)")
ax.set_title("Cost vs. repair price (mean ± 95% CI, 5 seeds)")
ax.grid(alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig("results/fig_kappa_sweep.png", dpi=160)

# 圖 2：DRQN 比 DP 多出的成本，幾乎全部來自多送錯的機器人
dp, dq = "Belief DP (delta=0.01)", "DRQN + aux head"
gap, fr = [], []
for x in kappas:
    if dp in data[x] and dq in data[x]:
        gap.append(np.mean([r["cost"] for r in data[x][dq]]) - np.mean([r["cost"] for r in data[x][dp]]))
        fr.append(20 * (np.mean([r["false_return"] for r in data[x][dq]])
                        - np.mean([r["false_return"] for r in data[x][dp]])))
fig, ax = plt.subplots(figsize=(7, 4))
i = np.arange(len(gap))
ax.bar(i - 0.2, gap, 0.4, color="#2a9d8f", label="DRQN cost − DP cost")
ax.bar(i + 0.2, fr, 0.4, color="#264653", label="20 × (extra false-return rate)")
ax.set_xticks(i, [f"κ = {x}" for x in kappas])
ax.set_ylabel("Cost units")
ax.set_title("The DRQN–DP gap is explained by extra false returns")
ax.axhline(0, color="k", lw=0.8); ax.grid(axis="y", alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig("results/fig_false_return_gap.png", dpi=160)
print("saved results/fig_kappa_sweep.png and results/fig_false_return_gap.png")