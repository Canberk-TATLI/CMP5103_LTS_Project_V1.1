# CMP5103_LTS_Project_V1.1
# Levin Tree Search with Context Models (LTS+CM) on the 15-Puzzle

Independent reimplementation and ablation study of **Levin Tree Search with Context Models (LTS+CM)** (Orseau, Hutter, & Lelis, IJCAI 2023) for the **CMP5103** reproducibility project.

This repository contains the modular Python source code, experiment scripts, saved metrics (`results/metrics.json`), and figures referenced in the accompanying PDF report.

---

## Project Structure

```text
CMP5103_LTS_Project_V1.1/
├── docs/
│   └── assets/
│       ├── Figure_1_reproduction.png   # Main reproduction plot (LTS+CM vs. LTS+NN vs. Uniform)
│       ├── figure_2_ablation.png       # Last-action ablation plot
│       └── figure_3_soft_veto.png      # Product-of-Experts "Soft Veto" illustration
├── experiments/
│   ├── run_experiments.py              # Multi-seed training & evaluation script
│   └── generate_plots.py               # Generates all figures from results/metrics.json
├── results/
│   └── metrics.json                    # Mean & std results across 3 seeds
├── src/
│   ├── env.py                          # Immutable tuple-based 15-Puzzle environment
│   ├── context_model.py                # Relative tiling windows & product mixing in log-space
│   ├── lts.py                          # Budgeted Levin Tree Search (Algorithm 1)
│   ├── optimizer.py                    # Analytical gradient & L-BFGS-B convex optimization
│   └── baselines.py                    # UniformPolicy and PyTorch NeuralLTSPolicy (LTS+NN)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Environment Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Canberk-TATLI/CMP5103_LTS_Project_V1.1.git
   cd CMP5103_LTS_Project_V1.1
   ```

2. **Install dependencies** (Python 3.9+ recommended):
   ```bash
   pip install -r requirements.txt
   ```
   Core packages: `numpy`, `scipy`, `torch`, `matplotlib`.

---

## Reproducing the Results and Figures

1. **Run all experiments** (3 seeds: `42, 123, 999`; saves output to `results/metrics.json`):
   ```bash
   python -m experiments.run_experiments
   ```
   *Estimated runtime:* ~45–50 minutes on a single CPU core (Google Colab CPU, 0 GPU-hours).

2. **Generate all plots** (reads `results/metrics.json` and saves PNG figures into `docs/assets/`):
   ```bash
   python -m experiments.generate_plots
   ```

> **Note:** Make sure `requirements.txt`, `results/metrics.json`, `experiments/run_experiments.py`, and `src/optimizer.py` are lowercase in your local clone so Python module imports and file paths work properly on case-sensitive systems (Linux/macOS).

---

## Summary of Results (15-Puzzle, 4×4)

Percentage of 150 unseen test instances (scrambled 22 steps from the goal) solved under each node expansion budget (mean ± 1 std across 3 seeds):

| Method | B = 100 | B = 250 | B = 500 | B = 1000 | B = 2000 | B = 4000 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LTS+Uniform** | 0.2 ± 0.3% | 0.2 ± 0.3% | 0.2 ± 0.3% | 0.7 ± 0.0% | 1.1 ± 0.3% | 2.0 ± 0.9% |
| **LTS+NN** | 1.3 ± 0.0% | 2.4 ± 0.8% | 3.3 ± 1.1% | 4.7 ± 1.4% | 5.8 ± 1.9% | 9.3 ± 2.4% |
| **LTS+CM (Full)** | **8.9 ± 2.2%** | **13.8 ± 1.1%** | **22.2 ± 3.7%** | **32.0 ± 4.5%** | **40.0 ± 4.7%** | **52.7 ± 5.5%** |
| **LTS+CM (No Last-Action)** | 8.7 ± 1.1% | 12.7 ± 0.9% | 20.0 ± 1.1% | 26.7 ± 2.0% | 37.6 ± 2.7% | 46.4 ± 3.6% |

### Figures

- **Main Reproduction:** `docs/assets/Figure_1_reproduction.png` — LTS+CM reaches 52.7% at a budget of 4,000 nodes vs. 9.3% for LTS+NN.
- **Ablation Study (Beyond the Paper):** `docs/assets/figure_2_ablation.png` — Removing the `last-action` context set drops solve rate by 5.3 percentage points at B=1,000 and 6.2 percentage points at B=4,000.
- **Method Illustration:** `docs/assets/figure_3_soft_veto.png` — Worked example of Product-of-Experts "soft veto" mixing.

---

## Reference

- Orseau, L., Hutter, M., & Lelis, L. H. S. (2023). Levin tree search with context models. In *Proceedings of the Thirty-Second International Joint Conference on Artificial Intelligence (IJCAI-23)* (pp. 5622–5630). [https://doi.org/10.24963/ijcai.2023/624](https://doi.org/10.24963/ijcai.2023/624)

## License & Academic Integrity

This repository is submitted as part of the CMP5103 Individual Reproducibility Project. See the accompanying PDF report for the full methodology explanation, implementation details, and APA 7 AI use declaration.
