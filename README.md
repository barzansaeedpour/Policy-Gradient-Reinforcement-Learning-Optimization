# A Policy-Gradient Reinforcement Learning Framework for Informed Initialization of Global Optimizers

> **Note for Reviewers:** This repository contains the official source code and supplementary materials for the manuscript submitted to *Applied Soft Computing* (Manuscript Number: **ASOC-D-26-11483**).

## 📌 Overview

This project implements a hybrid optimization framework that leverages a lightweight Neural Network (NN) trained via a brief policy-gradient reinforcement learning phase to generate informed initial populations for global optimizers like Particle Swarm Optimization (PSO) and Differential Evolution (DE).

By combining targeted exploitation seeds from the NN with randomly sampled exploration seeds, the framework significantly improves early-stage convergence and final solution quality on complex, multimodal fitness landscapes (evaluated at $D=30$ and $D=50$).

## ⚙️ Prerequisites & Installation

The code is written in Python 3.12.1 To install the required dependencies, run:
```bash
git clone https://github.com/barzansaeedpour/Policy-Gradient-Reinforcement-Learning-Optimization.git
```

```bash
cd Policy-Gradient-Reinforcement-Learning-Optimization
```

```bash
pip install -r requirements.txt
```

*(Note: Standard packages such as `numpy`, `scipy`, `matplotlib`, and `torch` are required.)*

## 🚀 How to Run

To run an optimization benchmark and reproduce the results discussed in the paper, use the following simple command:

bash
# Example: Run the proposed NN-guided PSO on the Ackley function for 30 runs
python main.py --algorithm proposed --function Ackley --dim 30 --runs 30

### Supported Arguments:
* `--algorithm`: Choose from `proposed` (NN-PSO), `pso`, `de`, `gwo`, `nn_init_de`, or `nn_only`.
* `--function`: Benchmark function name (e.g., `Ackley`, `Rastrigin`, `Schwefel`, `Levy`, `Sphere`, `Rosenbrock`).
* `--dim`: Problem dimensionality (e.g., $30$ or $50$).
* `--runs`: Number of independent runs for statistical reporting.

## 📂 Repository Structure

* `main.py`: Entry point for running optimization experiments and statistical tests.
* `algorithms/`: Implementations of standard optimizers (PSO, DE, GWO) and the proposed NN-guided hybrid variants.
* `benchmarks/`: Definitions of the multimodal and unimodal benchmark test functions.
* `utils/`: Helper functions for policy-gradient training, logging, and plotting convergence curves.

## ✉️ Contact

If you have any questions during the review process, please contact the corresponding author via the journal's editorial system or reach out to:
* **Barzan Saeedpour** - barzansaeedpour@gmail.com
* **Eghbal Hosseini** - kseghbalhosseini@gmail.com
