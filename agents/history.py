"""把 agent 看得到的歷史變成神經網路的輸入（只用 NumPy，不需要 PyTorch）。

觀測沿用 constants.py 的 BIN_EDGES，和 Belief DP 用同一套離散化：
力 / 關節 / 視覺各 4 個 bin，舉起測試 3 種結果。
"""
import numpy as np
from constants import ACTIONS, REPAIRS, H, BIN_EDGES, N_OBS

N_ACTIONS = len(ACTIONS)                                   # 9
OBS_OFFSET = np.cumsum([0] + [N_OBS[t] for t in range(4)]) # 0, 4, 8, 12, 15
OBS_DIM = int(OBS_OFFSET[-1])                              # 15
STEP_DIM = N_ACTIONS + OBS_DIM + len(REPAIRS) + 1          # 9 + 15 + 3 + 1 = 28


def obs_bin(a, obs):
    """測試讀數 → bin 編號。舉起測試本來就是 0/1/2。"""
    if a == 3:
        return int(obs)
    return int(np.searchsorted(BIN_EDGES[a], obs))


class History:
    """記錄這一集發生過的事。

    step_input():  給 GRU 的輸入，只描述「上一步」：
                   上一個動作 (9) + 上一個觀測 (15) + 修過哪些 (3) + 已用步數比例 (1)
    legal_mask():  已經做過的修理再做也沒用，所以遮掉。
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.t = 0
        self.prev_action = None
        self.prev_obs_onehot = np.zeros(OBS_DIM, np.float32)
        self.repairs_tried = np.zeros(len(REPAIRS), np.float32)

    def update(self, a, obs):
        self.t += 1
        self.prev_action = a
        self.prev_obs_onehot = np.zeros(OBS_DIM, np.float32)
        if obs is not None:                                  # 修理沒有觀測
            self.prev_obs_onehot[OBS_OFFSET[a] + obs_bin(a, obs)] = 1.0
        if a in REPAIRS:
            self.repairs_tried[a - REPAIRS[0]] = 1.0

    def step_input(self):
        act = np.zeros(N_ACTIONS, np.float32)
        if self.prev_action is not None:
            act[self.prev_action] = 1.0
        return np.concatenate([act, self.prev_obs_onehot, self.repairs_tried,
                               [self.t / H]]).astype(np.float32)

    def legal_mask(self):
        m = np.ones(N_ACTIONS, bool)
        for i, tried in enumerate(self.repairs_tried):
            if tried:
                m[REPAIRS[i]] = False
        return m