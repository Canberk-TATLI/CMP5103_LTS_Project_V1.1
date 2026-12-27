from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.env import SlidingTileEnv
class UniformPolicy:
    def predict_probs(
        self,
        state: Tuple[int, ...],
        last_action: Optional[int],
        valid_actions: List[int],
        use_exploration: bool = True,
    ) -> Dict[int, float]:
        p = 1.0 / len(valid_actions)
        return {a: p for a in valid_actions}


class NeuralLTSPolicy(nn.Module):
    def __init__(self, board_size: int = 4, eps_mix: float = 1e-3):
        super().__init__()
        self.board_size = board_size
        self.num_cells = board_size * board_size
        self.eps_mix = eps_mix

        in_dim = self.num_cells * self.num_cells
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 4),
        )

    def encode_state(self, state: Tuple[int, ...]) -> torch.Tensor:
        tensor = torch.tensor(state, dtype=torch.long)
        one_hot = F.one_hot(tensor, num_classes=self.num_cells).float()
        return one_hot.view(-1)

    @torch.no_grad()
    def predict_probs(
        self,
        state: Tuple[int, ...],
        last_action: Optional[int],
        valid_actions: List[int],
        use_exploration: bool = True,
    ) -> Dict[int, float]:
        x = self.encode_state(state).unsqueeze(0)
        logits = self.net(x).squeeze(0)

        valid_logits = logits[valid_actions]
        p_soft = F.softmax(valid_logits, dim=0).cpu().numpy()

        n_valid = len(valid_actions)
        probs = {}
        for i, a in enumerate(valid_actions):
            if use_exploration:
                probs[a] = float((1.0 - self.eps_mix) * p_soft[i] + (self.eps_mix / n_valid))
            else:
                probs[a] = float(p_soft[i])
        return probs


def train_neural_policy(
    env: SlidingTileEnv,
    policy: NeuralLTSPolicy,
    trajectories: List[Tuple[Tuple[int, ...], List[int]]],
    epochs: int = 15,
    lr: float = 1e-3,
):
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    policy.train()

    for _ in range(epochs):
        optimizer.zero_grad()
        total_loss = torch.tensor(0.0)

        for start_state, path in trajectories:
            state = start_state
            log_pi = torch.tensor(0.0)
            for a in path:
                valid = env.get_valid_actions(state)
                x = policy.encode_state(state).unsqueeze(0)
                logits = policy.net(x).squeeze(0)
                valid_logits = logits[valid]
                log_probs = F.log_softmax(valid_logits, dim=0)
                chosen_idx = valid.index(a)
                log_pi = log_pi + log_probs[chosen_idx]
                state = env.step(state, a)

            clamped_log_pi = torch.clamp(log_pi, min=-15.0)
            total_loss = total_loss + len(path) * torch.exp(-clamped_log_pi)

        loss = total_loss / max(1, len(trajectories))
        loss.backward()
        optimizer.step()
