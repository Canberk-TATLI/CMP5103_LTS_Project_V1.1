import math
from typing import List, Tuple
import numpy as np
from scipy.optimize import minimize
from src.env import SlidingTileEnv
from src.context_model import ContextModel4x4
def optimize_model(
    env: SlidingTileEnv,
    model: ContextModel4x4,
    solved_trajectories: List[Tuple[Tuple[int, ...], List[int]]],
    reg_lambda: float = 5.0,
):
    parsed_trajs = []
    unique_keys = set()

    for start_state, path in solved_trajectories:
        state = start_state
        last_a = None
        steps = []
        for a in path:
            valid = env.get_valid_actions(state)
            ctx = model.extract_contexts(state, last_a)
            for item in ctx:
                unique_keys.add(item)
            steps.append((ctx, valid, a))
            state = env.step(state, a)
            last_a = a
        parsed_trajs.append(steps)

    key_list = sorted(list(unique_keys), key=lambda x: (x[0], str(x[1])))
    key_to_idx = {k: i for i, k in enumerate(key_list)}

    x0 = np.concatenate([model.get_beta(m, k) for m, k in key_list])
    bounds = [(model.beta_min, 0.0)] * len(x0)

    def loss_and_grad(x: np.ndarray) -> Tuple[float, np.ndarray]:
        betas = x.reshape(-1, 4)
        total_loss = 0.0
        grad = np.zeros_like(betas)

        for steps in parsed_trajs:
            d = len(steps)
            log_pi_path = 0.0
            step_cache = []

            for ctx, valid, chosen_a in steps:
                idxs = [key_to_idx[c] for c in ctx]
                scores = np.array([np.sum(betas[idxs, a]) for a in valid])
                max_s = np.max(scores)
                log_sum_exp = max_s + np.log(np.sum(np.exp(scores - max_s)))
                p_mix = np.exp(scores - log_sum_exp)

                chosen_pos = valid.index(chosen_a)
                log_pi_path += scores[chosen_pos] - log_sum_exp
                step_cache.append((idxs, valid, chosen_a, p_mix))

            traj_loss = d * math.exp(-log_pi_path)
            total_loss += traj_loss

            for idxs, valid, chosen_a, p_mix in step_cache:
                for pos, a in enumerate(valid):
                    indicator = 1.0 if a == chosen_a else 0.0
                    g_val = traj_loss * (p_mix[pos] - indicator)
                    for idx in idxs:
                        grad[idx, a] += g_val

        diff = x - model.beta_0
        total_loss += reg_lambda * np.sum(diff ** 2)
        grad_flat = grad.ravel() + 2.0 * reg_lambda * diff
        return total_loss, grad_flat

    res = minimize(loss_and_grad, x0, method="L-BFGS-B", jac=True, bounds=bounds)

    updated = res.x.reshape(-1, 4)
    for i, (m_idx, key) in enumerate(key_list):
        model.mutex_tables[m_idx][key] = updated[i]
