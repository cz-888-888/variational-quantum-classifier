"""Exp2: optimizer behaviour on the VQC — Adam vs SGD.

Trains the same VQC (same data, same initialisation per seed) under three
optimizer configurations and plots training-loss curves, mean +/- 1 std over
seeds. SGD is shown at the Adam learning rate AND at a larger tuned rate,
because "SGD at Adam's lr" alone conflates optimizer choice with step-size
choice. Saves results/exp2_optimizers.png.

Run from the repo root:  python experiments/exp2_optimizers.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import DATASETS
from src.train import set_seed, train_model
from src.vqc import VQC

N_LAYERS = 3
SEEDS = range(5)
EPOCHS = 60
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

OPTIMIZERS = {
    "Adam (lr=0.05)": lambda params: torch.optim.Adam(params, lr=0.05),
    "SGD (lr=0.05)": lambda params: torch.optim.SGD(params, lr=0.05),
    "SGD (lr=0.5)": lambda params: torch.optim.SGD(params, lr=0.5),
}
COLORS = {
    "Adam (lr=0.05)": "tab:blue",
    "SGD (lr=0.05)": "tab:orange",
    "SGD (lr=0.5)": "tab:green",
}


def run():
    RESULTS_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(11, 4), sharey=True)

    for ax, (ds_name, load) in zip(axes, DATASETS.items()):
        for opt_name, opt_fn in OPTIMIZERS.items():
            histories = []
            for seed in SEEDS:
                X_train, _, y_train, _ = load(seed)
                # Same seed => identical initial angles across optimizers,
                # so curves differ only by the optimizer.
                set_seed(seed)
                model = VQC(n_qubits=X_train.shape[1], n_layers=N_LAYERS)
                history = train_model(
                    model, X_train, y_train, epochs=EPOCHS, optimizer_fn=opt_fn
                )
                histories.append(history)
                print(f"[{ds_name}] seed {seed}  {opt_name:15s} final loss {history[-1]:.4f}")
            histories = np.array(histories)
            mean, std = histories.mean(axis=0), histories.std(axis=0)
            epochs = np.arange(1, EPOCHS + 1)
            color = COLORS[opt_name]
            ax.plot(epochs, mean, label=opt_name, color=color)
            ax.fill_between(epochs, mean - std, mean + std, alpha=0.2, color=color)
        ax.set_title(ds_name)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Training loss (BCE)")
    axes[0].legend()
    fig.suptitle("VQC training loss by optimizer (mean +/- 1 std over 5 seeds)")
    fig.tight_layout()
    out = RESULTS_DIR / "exp2_optimizers.png"
    fig.savefig(out, dpi=150)
    print(f"Saved plot to {out}")


if __name__ == "__main__":
    run()
