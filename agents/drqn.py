"""David Chen — Recurrent DQN（GRU 記憶）＋ 輔助故障預測頭（延伸）。

符合 evaluate.py 的 agent 介面：reset()、act()、observe(a, obs)。

用法（在 repo 根目錄執行）：
    python -m agents.drqn --smoke                      # 1 分鐘檢查程式能跑
    python -m agents.drqn --kappa 1 --seed 0 --beta 0  # 訓練一個模型
    python -m agents.drqn --all                        # 4 個 κ × 5 個 seed，β = 0 與 0.5
    python -m agents.drqn --plot                       # 畫 β = 0 vs 0.5 的學習曲線
模型存在 models/，訓練紀錄存在 results/。evaluate.py 會自動載入已訓練好的模型。
"""
import argparse
import copy
import csv
import glob
import os
import random
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from constants import H, RETURN
from sim import RobotEnv, make_episodes
from agents.history import History, N_ACTIONS, STEP_DIM

N_FAULTS = 4
MODEL_DIR, RESULT_DIR = "models", "results"


# ---------------------------------------------------------------- 1. 網路
class DRQN(nn.Module):
    """x_t → 編碼層 → GRU（記憶）→ Q 值（9 個）＋ 故障預測（4 類）。"""

    def __init__(self, in_dim=STEP_DIM, hidden=64):
        super().__init__()
        self.enc = nn.Linear(in_dim, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.q_head = nn.Linear(hidden, N_ACTIONS)
        self.aux_head = nn.Linear(hidden, N_FAULTS)

    def forward(self, x, h=None):
        z, h = self.gru(F.relu(self.enc(x)), h)
        return self.q_head(z), self.aux_head(z), h


# ---------------------------------------------------------------- 2. agent（evaluate.py 介面）
class DRQNAgent:
    def __init__(self, net, eps=0.0, seed=0):
        self.net, self.eps = net, eps
        self.rng = np.random.default_rng(seed)
        self.hist = History()
        self.reset()

    def reset(self):
        self.hist.reset()
        self.h = None                  # 每一集開始一定要清空記憶
        self.fault_pred = 0
        self.inputs, self.masks = [], []

    def act(self):
        x = self.hist.step_input()
        mask = self.hist.legal_mask()
        with torch.no_grad():          # 不論是否探索，GRU 都要往前走一步
            q, aux, self.h = self.net(torch.from_numpy(x)[None, None], self.h)
        q = q[0, 0].numpy()
        self.fault_pred = int(aux[0, 0].argmax())
        if self.rng.random() < self.eps:
            a = int(self.rng.choice(np.flatnonzero(mask)))
        else:
            q[~mask] = -1e9
            a = int(np.argmax(q))
        self.inputs.append(x)
        self.masks.append(mask)
        return a

    def observe(self, a, obs):
        self.hist.update(a, obs)


# ---------------------------------------------------------------- 3. 一批「整集」的梯度更新
def make_batch(episodes):
    """把長短不一的集補齊到 H 步；V 標出哪些是真的步驟。"""
    B = len(episodes)
    X = np.zeros((B, H, STEP_DIM), np.float32)
    A = np.zeros((B, H), np.int64)
    R = np.zeros((B, H), np.float32)
    M = np.ones((B, H, N_ACTIONS), bool)   # 補齊處設為全合法，避免 -inf
    D = np.zeros((B, H), np.float32)
    V = np.zeros((B, H), np.float32)
    Fy = np.zeros(B, np.int64)
    for i, ep in enumerate(episodes):
        T = len(ep["a"])
        X[i, :T], A[i, :T], R[i, :T], M[i, :T] = ep["x"], ep["a"], ep["r"], ep["m"]
        D[i, T - 1], V[i, :T], Fy[i] = 1.0, 1.0, ep["fault"]
    return [torch.from_numpy(t) for t in (X, A, R, M, D, V, Fy)]


def train_step(net, target, opt, batch, gamma, beta, double):
    X, A, R, M, D, V, Fy = batch
    q_all, aux_all, _ = net(X)                         # 從每集開頭重新展開 GRU
    q = q_all.gather(2, A[..., None]).squeeze(2)
    with torch.no_grad():
        qt_all, _, _ = target(X)
        m_next = M[:, 1:]
        if double:   # Double DQN：線上網路選動作、目標網路評分
            a2 = q_all[:, 1:].detach().masked_fill(~m_next, -1e9).argmax(2)
            q_next = qt_all[:, 1:].gather(2, a2[..., None]).squeeze(2)
        else:        # Proposal 原始公式
            q_next = qt_all[:, 1:].masked_fill(~m_next, -1e9).max(2).values
        q_next = torch.cat([q_next, torch.zeros_like(q_next[:, :1])], dim=1)
        y = R + gamma * (1 - D) * q_next
    td = F.smooth_l1_loss(q, y, reduction="none")
    loss = (td * V).sum() / V.sum()                    # 補齊的步驟不算
    if beta > 0:                                       # 延伸：輔助故障預測
        ce = F.cross_entropy(aux_all.reshape(-1, N_FAULTS),
                             Fy[:, None].expand(-1, H).reshape(-1), reduction="none")
        loss = loss + beta * (ce * V.reshape(-1)).sum() / V.sum()
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 10.0)
    opt.step()


# ---------------------------------------------------------------- 4. 評估（和 evaluate.run 同樣的雜訊）
def run_eval(agent, episodes, kappa, seed):
    env = RobotEnv(kappa)
    costs, false_ret, hits = [], 0, 0
    for i, (f, sig) in enumerate(episodes):
        env.reset(f, sig, np.random.default_rng([seed, i]))
        agent.reset()
        total, done = 0.0, False
        while not done:
            a = agent.act()
            obs, c, done = env.step(a)
            agent.observe(a, obs)
            total += c
        costs.append(total)
        false_ret += int(a == RETURN and not env.healthy())
        hits += int(agent.fault_pred == f)
    n = len(episodes)
    return {"cost": float(np.mean(costs)), "false_return": false_ret / n, "fault_acc": hits / n}


# ---------------------------------------------------------------- 5. 訓練
def tag(kappa, seed, beta):
    return f"drqn_b{beta}_k{kappa}_s{seed}"


def train(kappa=1.0, seed=0, episodes=30_000, beta=0.5, lr=5e-4, batch_size=32,
          gamma=1.0, target_every=1000, eps_frac=0.6, eval_every=2000, double=True,
          buffer_size=10_000, verbose=True):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    # 訓練 / 驗證用的機器人：和 evaluate.py 的測試集（rng 1000+seed）分開，且只用訓練嚴重度
    train_eps = make_episodes(10_000, np.random.default_rng(seed), heldout_frac=0.0)
    val_eps = make_episodes(1_000, np.random.default_rng(500 + seed), heldout_frac=0.0)
    env = RobotEnv(kappa)

    net = DRQN()
    target = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    agent = DRQNAgent(net, seed=seed)
    buffer = deque(maxlen=buffer_size)
    warmup = min(500, episodes // 3)

    best_cost, best_state, log, n_updates, t0 = float("inf"), None, [], 0, time.time()
    for ep in range(episodes):
        agent.eps = max(0.05, 1.0 - ep / (eps_frac * episodes))
        f, sig = train_eps[ep % len(train_eps)]                # 循環使用 10,000 台
        env.reset(f, sig, np.random.default_rng([seed, 1_000_000 + ep]))  # 每次新雜訊
        agent.reset()
        done, actions, rewards = False, [], []
        while not done:
            a = agent.act()
            obs, c, done = env.step(a)
            agent.observe(a, obs)
            actions.append(a)
            rewards.append(-c / 10.0)                           # 獎勵 = -成本 / 10
        buffer.append({"x": np.stack(agent.inputs), "m": np.stack(agent.masks),
                       "a": np.array(actions), "r": np.array(rewards, np.float32),
                       "fault": f})                             # 真實故障只用於訓練

        if len(buffer) >= warmup:
            for _ in range(2):
                train_step(net, target, opt, make_batch(random.sample(buffer, batch_size)),
                           gamma, beta, double)
                n_updates += 1
                if n_updates % target_every == 0:
                    target.load_state_dict(net.state_dict())

        if (ep + 1) % eval_every == 0 or ep + 1 == episodes:
            eps_backup, agent.eps = agent.eps, 0.0              # 評估一定 ε = 0
            val = run_eval(agent, val_eps, kappa, seed=10_000 + seed)
            agent.eps = eps_backup
            log.append({"episode": ep + 1, "epsilon": round(eps_backup, 3),
                        "seconds": round(time.time() - t0, 1), **val})
            if val["cost"] < best_cost:                         # 只留驗證集最好的模型
                best_cost, best_state = val["cost"], copy.deepcopy(net.state_dict())
            if verbose:
                print(f"ep {ep + 1:6d}  eps={eps_backup:.2f}  val_cost={val['cost']:.3f}  "
                      f"false_ret={val['false_return']:.3f}  fault_acc={val['fault_acc']:.3f}  "
                      f"best={best_cost:.3f}")

    net.load_state_dict(best_state)
    os.makedirs(MODEL_DIR, exist_ok=True); os.makedirs(RESULT_DIR, exist_ok=True)
    torch.save(net.state_dict(), os.path.join(MODEL_DIR, tag(kappa, seed, beta) + ".pt"))
    with open(os.path.join(RESULT_DIR, tag(kappa, seed, beta) + "_log.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0].keys()))
        w.writeheader(); w.writerows(log)
    agent.eps = 0.0
    return agent


def load_drqn(kappa, seed, beta):
    """給 evaluate.py 用：有訓練好的模型就載入，沒有就回傳 None。"""
    path = os.path.join(MODEL_DIR, tag(kappa, seed, beta) + ".pt")
    if not os.path.exists(path):
        return None
    net = DRQN()
    net.load_state_dict(torch.load(path))
    net.eval()
    return DRQNAgent(net, eps=0.0, seed=seed)


# ---------------------------------------------------------------- 6. 學習曲線
def plot_learning_curves(kappa=1.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t_crit = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
    fig, ax = plt.subplots(figsize=(7, 4))
    for beta, color in ((0.0, "#6a4c93"), (0.5, "#2a9d8f")):
        runs = []
        for path in glob.glob(os.path.join(RESULT_DIR, f"drqn_b{beta}_k{kappa}_s*_log.csv")):
            rows = list(csv.DictReader(open(path)))
            runs.append((np.array([float(r["episode"]) for r in rows]),
                         np.array([float(r["cost"]) for r in rows])))
        if not runs:
            continue
        n = min(len(r[0]) for r in runs)
        x, Y = runs[0][0][:n], np.stack([r[1][:n] for r in runs])
        mu = Y.mean(0)
        ci = t_crit.get(len(runs) - 1, 1.96) * Y.std(0, ddof=1) / np.sqrt(len(runs)) \
            if len(runs) > 1 else np.zeros_like(mu)
        label = "DRQN" if beta == 0 else f"DRQN + aux (β={beta})"
        ax.plot(x, mu, color=color, label=f"{label}, {len(runs)} seeds")
        ax.fill_between(x, mu - ci, mu + ci, color=color, alpha=0.15)
    ax.set_xlabel("Training episodes"); ax.set_ylabel("Validation cost (lower is better)")
    ax.set_title(f"DRQN learning curves (κ = {kappa})"); ax.legend()
    fig.tight_layout()
    out = os.path.join(RESULT_DIR, "drqn_learning_curves.png")
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--beta", type=float, default=0.5, help="輔助頭權重，0 = 關閉")
    p.add_argument("--episodes", type=int, default=30_000)
    p.add_argument("--no_double", action="store_true", help="改用 Proposal 原始的 max 目標")
    p.add_argument("--smoke", action="store_true", help="只跑 300 集檢查程式")
    p.add_argument("--all", action="store_true", help="跑全部 κ × seed × β")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()

    if args.plot:
        plot_learning_curves()
    elif args.all:
        for kappa in (0.5, 1.0, 2.0, 4.0):
            for seed in range(args.seeds):
                for beta in ((0.0, 0.5) if kappa == 1.0 else (0.5,)):
                    print(f"=== κ={kappa} seed={seed} β={beta} ===")
                    train(kappa, seed, args.episodes, beta, verbose=False,
                          double=not args.no_double)
    else:
        n = 300 if args.smoke else args.episodes
        agent = train(args.kappa, args.seed, n, args.beta,
                      eval_every=100 if args.smoke else 2000, double=not args.no_double)
        test = make_episodes(2000, np.random.default_rng(1000 + args.seed), heldout_frac=0.5)
        r = run_eval(agent, test, args.kappa, seed=args.seed)
        print(f"TEST (same episodes as evaluate.py): cost={r['cost']:.3f}  "
              f"false_return={r['false_return']:.3f}  fault_acc={r['fault_acc']:.3f}")