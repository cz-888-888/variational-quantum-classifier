"""Exp1: VQC vs logistic regression vs MLP on moons and digits 3-vs-8.

Parameter budgets are matched: the MLP hidden width is chosen so its
parameter count approximately equals the VQC's (n_layers * n_qubits * 3).
Test accuracy is reported as mean +/- std over 5 seeds; each seed changes
the data split, the noise realisation (moons) and every model's
initialisation. Saves results/exp1_benchmark.png and results/results.md.

Run from the repo root:  python experiments/exp1_benchmark.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines import LogisticRegression, count_parameters, matched_mlp
from src.data import DATASETS
from src.train import accuracy, set_seed, train_model
from src.vqc import VQC

N_LAYERS = 3
SEEDS = range(5)
EPOCHS = 60
LR = 0.05
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def run():
    RESULTS_DIR.mkdir(exist_ok=True)
    results = {}  # dataset -> model -> list of test accuracies
    param_counts = {}  # dataset -> model -> parameter count

    for ds_name, load in DATASETS.items():
        results[ds_name] = {"VQC": [], "LogReg": [], "MLP": []}
        for seed in SEEDS:
            X_train, X_test, y_train, y_test = load(seed)
            n_features = X_train.shape[1]
            set_seed(seed)

            vqc = VQC(n_qubits=n_features, n_layers=N_LAYERS)
            models = {
                "VQC": vqc,
                "LogReg": LogisticRegression(n_features),
                "MLP": matched_mlp(n_features, vqc.n_parameters),
            }
            for name, model in models.items():
                train_model(model, X_train, y_train, epochs=EPOCHS, lr=LR)
                acc = accuracy(model, X_test, y_test)
                results[ds_name][name].append(acc)
                print(f"[{ds_name}] seed {seed}  {name:6s}  test acc {acc:.3f}")
            param_counts[ds_name] = {
                name: count_parameters(m) for name, m in models.items()
            }

    print_and_save(results, param_counts)
    plot(results)


def print_and_save(results, param_counts):
    lines = [
        "# Results",
        "",
        "## Exp1: test accuracy, mean +/- std over 5 seeds",
        "",
        "| Dataset | Model | Params | Test accuracy |",
        "|---|---|---|---|",
    ]
    for ds_name, model_accs in results.items():
        for name, accs in model_accs.items():
            mean, std = np.mean(accs), np.std(accs)
            n_params = param_counts[ds_name][name]
            lines.append(f"| {ds_name} | {name} | {n_params} | {mean:.3f} +/- {std:.3f} |")
            print(f"{ds_name:10s} {name:6s} ({n_params:3d} params)  {mean:.3f} +/- {std:.3f}")
    (RESULTS_DIR / "results.md").write_text("\n".join(lines) + "\n")


def plot(results):
    fig, ax = plt.subplots(figsize=(7, 4))
    model_names = ["VQC", "LogReg", "MLP"]
    datasets = list(results)
    width = 0.25
    x = np.arange(len(datasets))
    for i, name in enumerate(model_names):
        means = [np.mean(results[ds][name]) for ds in datasets]
        stds = [np.std(results[ds][name]) for ds in datasets]
        ax.bar(x + (i - 1) * width, means, width, yerr=stds, capsize=4, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0.5, 1.05)
    ax.set_title("VQC vs classical baselines (matched parameter budget, 5 seeds)")
    ax.legend()
    fig.tight_layout()
    out = RESULTS_DIR / "exp1_benchmark.png"
    fig.savefig(out, dpi=150)
    print(f"Saved plot to {out}")


if __name__ == "__main__":
    run()
