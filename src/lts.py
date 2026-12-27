import heapq
from typing import Dict, List, Optional, Tuple
from src.env import SlidingTileEnv
def levin_tree_search(
    env: SlidingTileEnv,
    start_state: Tuple[int, ...],
    model,
    budget: int,
) -> Tuple[str, Optional[List[int]], int]:
    pq = []
    counter = 0
    heapq.heappush(pq, (0.0, counter, 0, 1.0, start_state, None, []))

    visited: Dict[Tuple[int, ...], float] = {}
    expanded = 0

    while pq:
        d_pi, _, depth, pi_n, parent_state, action, path = heapq.heappop(pq)
        state = parent_state if action is None else env.step(parent_state, action)

        if env.is_goal(state):
            return "solved", path, expanded

        if visited.get(state, 0.0) >= pi_n:
            continue
        visited[state] = pi_n

        expanded += 1
        if expanded >= budget:
            return "budget_reached", None, expanded

        valid = env.get_valid_actions(state)
        last_a = path[-1] if path else None
        probs = model.predict_probs(state, last_a, valid, use_exploration=True)

        for a in valid:
            pi_child = pi_n * probs[a]
            d_child = depth + 1
            counter += 1
            heapq.heappush(
                pq, (d_child / pi_child, counter, d_child, pi_child, state, a, path + [a])
            )

    return "no_solution", None, expanded
