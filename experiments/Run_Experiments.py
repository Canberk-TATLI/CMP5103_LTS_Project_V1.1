import json
import os
import random
import time
import numpy as np
import torch
from src.env import SlidingTileEnv
from src.context_model import ContextModel4x4
from src.baselines import UniformPolicy, NeuralLTSPolicy, train_neural_policy
from src.lts import levin_tree_search
from src.optimizer import optimize_model
def evaluate_budgets(env, policy, test_set, budgets):
    results = {}
    for b in budgets:
        solved_count = 0
        expansions = []
        t0 = time.perf_counter()
        for s in test_set:
            status, _, exp = levin_tree_search(env, s, policy, budget=b)
            if status == "solved":
                solved_count += 1
            expansions.append(exp)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(test_set)
        results[str(b)] = {
            "solved_pct": 100.0 * solved_count / len(test_set),
            "mean_expansions": float(np.mean(expansions)),
            "time_ms": float(elapsed_ms),
        }
    return results


def run_all():
    seeds = [42, 123, 999]
    eval_budgets = [100, 250, 500, 1000, 2000, 4000]
    bootstrap_budgets = [300, 800, 1500, 3000]

    env = SlidingTileEnv(size=4)
    methods = ["LTS+Uniform", "LTS+NN", "LTS+CM (Full)", "LTS+CM (No Last-Action)"]
    raw_logs = {m: {str(b): [] for b in eval_budgets} for m in methods}

    for seed in seeds:
        print(f"\n=== Seed {seed} Proceeding ===")
        rng = random.Random(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)

        train_set = [env.generate_instance(rng.randint(6, 22), rng) for _ in range(400)]
        test_set = [env.generate_instance(22, rng) for _ in range(150)]

        # 1. LTS+Uniform
        uni = UniformPolicy()
        res_uni = evaluate_budgets(env, uni, test_set, eval_budgets)
        for b in eval_budgets:
            raw_logs["LTS+Uniform"][str(b)].append(res_uni[str(b)]["solved_pct"])
        print("  -> LTS+Uniform completed.")

        # 2. LTS+NN
        nn_policy = NeuralLTSPolicy(board_size=4)
        for b in bootstrap_budgets:
            trajs = []
            for s in train_set:
                st, path, _ = levin_tree_search(env, s, nn_policy, budget=b)
                if st == "solved" and path:
                    trajs.append((s, path))
            if trajs:
                train_neural_policy(env, nn_policy, trajs)
        res_nn = evaluate_budgets(env, nn_policy, test_set, eval_budgets)
        for b in eval_budgets:
            raw_logs["LTS+NN"][str(b)].append(res_nn[str(b)]["solved_pct"])
        print("  -> LTS+NN completed.")

        # 3. LTS+CM (Full)
        cm_full = ContextModel4x4(board_size=4, use_last_action=True)
        for b in bootstrap_budgets:
            trajs = []
            for s in train_set:
                st, path, _ = levin_tree_search(env, s, cm_full, budget=b)
                if st == "solved" and path:
                    trajs.append((s, path))
            if trajs:
                optimize_model(env, cm_full, trajs)
        res_cm = evaluate_budgets(env, cm_full, test_set, eval_budgets)
        for b in eval_budgets:
            raw_logs["LTS+CM (Full)"][str(b)].append(res_cm[str(b)]["solved_pct"])
        print("  -> LTS+CM (Full) tamamlandı.")

        # 4. Extension: LTS+CM (No Last-Action)
        cm_abl = ContextModel4x4(board_size=4, use_last_action=False)
        for b in bootstrap_budgets:
            trajs = []
            for s in train_set:
                st, path, _ = levin_tree_search(env, s, cm_abl, budget=b)
                if st == "solved" and path:
                    trajs.append((s, path))
            if trajs:
                optimize_model(env, cm_abl, trajs)
        res_abl = evaluate_budgets(env, cm_abl, test_set, eval_budgets)
        for b in eval_budgets:
            raw_logs["LTS+CM (No Last-Action)"][str(b)].append(res_abl[str(b)]["solved_pct"])
        print("  -> LTS+CM (Ablasyon) completed.")

    summary = {"budgets": eval_budgets, "seeds": seeds, "methods": {}}
    for m in methods:
        summary["methods"][m] = {"mean": [], "std": []}
        for b in eval_budgets:
            vals = raw_logs[m][str(b)]
            summary["methods"][m]["mean"].append(float(np.mean(vals)))
            summary["methods"][m]["std"].append(float(np.std(vals)))

    os.makedirs("results", exist_ok=True)
    with open("results/metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nBitti! Sonuçlar 'results/metrics.json' saved file.")


if __name__ == "__main__":
    run_all()
