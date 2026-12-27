import json
import os
import matplotlib.pyplot as plt
import numpy as np


def generate_all_plots():
    os.makedirs("docs/assets", exist_ok=True)
    with open("results/metrics.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    budgets = np.array(data["budgets"])

    # ---------------------------------------------------------
    # FIGURE 1: Main Reproduction (LTS+CM vs LTS+NN vs Uniform)
    # ---------------------------------------------------------
    plt.figure(figsize=(8, 5), dpi=150)
    main_methods = ["LTS+CM (Full)", "LTS+NN", "LTS+Uniform"]
    colors = {"LTS+CM (Full)": "#1f77b4", "LTS+NN": "#d62728", "LTS+Uniform": "#7f7f7f"}

    for m in main_methods:
        mean = np.array(data["methods"][m]["mean"])
        std = np.array(data["methods"][m]["std"])
        plt.plot(budgets, mean, marker="o", linewidth=2.2, label=m, color=colors[m])
        plt.fill_between(budgets, np.clip(mean - std, 0, 100), np.clip(mean + std, 0, 100),
                         color=colors[m], alpha=0.18)

    plt.title("15-Puzzle (4x4): Problems Solved by Node Budget (3 Seeds)", fontsize=12)
    plt.xlabel("Node Expansion Budget", fontsize=11)
    plt.ylabel("Problems Solved (%)", fontsize=11)
    plt.ylim(-2, 105)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    plt.savefig("docs/assets/fig1_reproduction.png")
    plt.close()

    # ---------------------------------------------------------
    # FIGURE 2: Extension Experiment (Last-Action Ablation)
    # ---------------------------------------------------------
    plt.figure(figsize=(8, 5), dpi=150)
    abl_methods = ["LTS+CM (Full)", "LTS+CM (No Last-Action)"]
    abl_colors = {"LTS+CM (Full)": "#1f77b4", "LTS+CM (No Last-Action)": "#ff7f0e"}

    for m in abl_methods:
        mean = np.array(data["methods"][m]["mean"])
        std = np.array(data["methods"][m]["std"])
        plt.plot(budgets, mean, marker="s", linewidth=2.2, label=m, color=abl_colors[m])
        plt.fill_between(budgets, np.clip(mean - std, 0, 100), np.clip(mean + std, 0, 100),
                         color=abl_colors[m], alpha=0.18)

    plt.title("Extension (Ablation): Effect of the Last-Action Context Set", fontsize=12)
    plt.xlabel("Node Expansion Budget", fontsize=11)
    plt.ylabel("Problems Solved (%)", fontsize=11)
    plt.ylim(-2, 105)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    plt.savefig("docs/assets/fig2_ablation.png")
    plt.close()

    # ---------------------------------------------------------
    # FIGURE 3: Method Illustration (Product-of-Experts "Soft Veto")
    # ---------------------------------------------------------
    actions = ["Up", "Down", "Left", "Right"]
    p_tile = np.array([0.25, 0.25, 0.25, 0.25])        # Window context is uncertain
    p_last_act = np.array([0.33, 0.001, 0.33, 0.339])  # Just moved Up -> Veto Down!
    p_combined = (p_tile * p_last_act) / np.sum(p_tile * p_last_act)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), dpi=150, sharey=True)
    titles = [
        "1. Window Context\n(Uncertain / Uniform)",
        "2. Last-Action Context\n(Vetoes the 'Down' Action)",
        "3. Product Mixing Result\n(Normalized Product)",
    ]
    dists = [p_tile, p_last_act, p_combined]
    bar_colors = ["#6baed6", "#fd8d3c", "#2ca02c"]

    for ax, title, dist, col in zip(axes, titles, dists, bar_colors):
        bars = ax.bar(actions, dist, color=col, edgecolor="black", alpha=0.85)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 0.55)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bar, val in zip(bars, dist):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015,
                    f"{val:.3f}", ha="center", fontsize=8.5)

    axes[0].set_ylabel("Action Probability", fontsize=10)
    plt.tight_layout()
    plt.savefig("docs/assets/fig3_soft_veto.png")
    plt.close()

    print("Plots saved to docs/assets/ directory.")


if __name__ == "__main__":
    generate_all_plots()
