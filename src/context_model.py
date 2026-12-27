import math
from typing import Dict, List, Optional, Tuple
import numpy as np
class ContextModel4x4:
    def __init__(
        self,
        board_size: int = 4,
        eps_low: float = 1e-4,
        eps_mix: float = 1e-3,
        use_last_action: bool = True,
    ):
        self.size = board_size
        self.eps_low = eps_low
        self.eps_mix = eps_mix
        self.use_last_action = use_last_action
        self.beta_min = math.log(eps_low)
        self.beta_0 = (1.0 - 1.0 / 4.0) * self.beta_min

        self.windows = [
            [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1)],
            [(0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1)],
            [(-1, -1), (-1, 0), (0, -1), (0, 0), (1, -1), (1, 0)],
            [(-1, 0), (-1, 1), (0, 0), (0, 1), (1, 0), (1, 1)],
        ]
        num_tables = len(self.windows) + (1 if use_last_action else 0)
        self.mutex_tables: List[Dict[Tuple, np.ndarray]] = [
            {} for _ in range(num_tables)
        ]

    def get_beta(self, mutex_idx: int, key: Tuple) -> np.ndarray:
        table = self.mutex_tables[mutex_idx]
        if key not in table:
            table[key] = np.full(4, self.beta_0, dtype=np.float64)
        return table[key]

    def extract_contexts(
        self, state: Tuple[int, ...], last_action: Optional[int]
    ) -> List[Tuple[int, Tuple]]:
        zr, zc = divmod(state.index(0), self.size)
        active = []

        for m_idx, offsets in enumerate(self.windows):
            pattern = []
            for dr, dc in offsets:
                nr, nc = zr + dr, zc + dc
                if not (0 <= nr < self.size and 0 <= nc < self.size):
                    pattern.append(-1)
                else:
                    idx = nr * self.size + nc
                    val = state[idx]
                    if val == 0:
                        pattern.append(0)
                    elif val == idx + 1:
                        pattern.append(1)
                    else:
                        pattern.append(2)
            active.append((m_idx, tuple(pattern)))

        if self.use_last_action:
            active.append((len(self.windows), (last_action,)))

        return active

    def predict_probs(
        self,
        state: Tuple[int, ...],
        last_action: Optional[int],
        valid_actions: List[int],
        use_exploration: bool = True,
    ) -> Dict[int, float]:
        active = self.extract_contexts(state, last_action)
        scores = np.zeros(len(valid_actions), dtype=np.float64)

        for m_idx, key in active:
            beta = self.get_beta(m_idx, key)
            for i, a in enumerate(valid_actions):
                scores[i] += beta[a]

        scores -= np.max(scores)
        exp_scores = np.exp(scores)
        p_mix = exp_scores / np.sum(exp_scores)

        n_valid = len(valid_actions)
        probs = {}
        for i, a in enumerate(valid_actions):
            if use_exploration:
                probs[a] = (1.0 - self.eps_mix) * p_mix[i] + (self.eps_mix / n_valid)
            else:
                probs[a] = float(p_mix[i])
        return probs
