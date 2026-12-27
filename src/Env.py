import random
from typing import List, Tuple
class SlidingTileEnv:
    def __init__(self, size: int = 4):
        self.size = size
        self.goal: Tuple[int, ...] = tuple(list(range(1, size * size)) + [0])

    def is_goal(self, state: Tuple[int, ...]) -> bool:
        return state == self.goal

    def get_valid_actions(self, state: Tuple[int, ...]) -> List[int]:
        r, c = divmod(state.index(0), self.size)
        return [
            a for a, (dr, dc) in DELTAS.items()
            if 0 <= r + dr < self.size and 0 <= c + dc < self.size
        ]

    def step(self, state: Tuple[int, ...], action: int) -> Tuple[int, ...]:
        z_idx = state.index(0)
        r, c = divmod(z_idx, self.size)
        dr, dc = DELTAS[action]
        n_idx = (r + dr) * self.size + (c + dc)
        lst = list(state)
        lst[z_idx], lst[n_idx] = lst[n_idx], lst[z_idx]
        return tuple(lst)

    def generate_instance(self, steps: int, rng: random.Random) -> Tuple[int, ...]:
        state = self.goal
        last_a = None
        for _ in range(steps):
            valid = self.get_valid_actions(state)
            if last_a is not None and OPPOSITE[last_a] in valid:
                valid.remove(OPPOSITE[last_a])
            a = rng.choice(valid)
            state = self.step(state, a)
            last_a = a
        return state
