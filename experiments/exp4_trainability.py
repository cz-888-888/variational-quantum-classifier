"""Exp4: trainability — gradient variance vs circuit depth and width.

For each (n_qubits, n_layers) configuration, draw 200 random initialisations
of the ansatz, compute the gradient of <Z_0> w.r.t. the FIRST parameter at
each, and record the variance of that gradient across initialisations.
Decaying variance with system size is the barren-plateau effect
(McClean et al. 2018, "Barren plateaus in quantum neural network training
landscapes"): for large circuits a random start almost certainly lands where
the landscape is exponentially flat, so gradient-based training stalls.

Gradients are computed with backprop — legitimate because exp3 showed it
agrees with the hardware method to machine precision, and 8,400 gradients
would be slow under parameter-shift. Saves results/exp4_trainability.png.

Run from the repo root:  python experiments/exp4_trainability.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.circuits import make_circuit
from src.train import set_seed

QUBITS = [2, 3, 4, 5, 6, 7, 8]
LAYERS = [1, 2, 3, 4, 5, 6]
N_SAMPLES = 200
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def grad_variance(n_qubits: int, n_layers: int) -> float:
    """Var over random inits of d<Z_0>/d(first parameter)."""
    circuit, _ = make_circuit(n_qubits, n_layers, diff_method="backprop")
    shape = qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=n_qubits)
    # One fixed input per configuration: the encoding is not what varies here.
    x = torch.rand(n_qubits, dtype=torch.float64) * np.pi
    grads = []
    for _ in range(N_SAMPLES):
        weights = (torch.rand(*shape, dtype=torch.float64) * 2 * np.pi).requires_grad_()
        circuit(x, weights).backward()
        grads.append(weights.grad[0, 0, 0].item())
    return float(np.var(grads))


def run():
    RESULTS_DIR.mkdir(exist_ok=True)
    set_seed(0)
    var = np.zeros((len(QUBITS), len(LAYERS)))
    for i, n_qubits in enumerate(QUBITS):
        for j, n_layers in enumerate(LAYERS):
            var[i, j] = grad_variance(n_qubits, n_layers)
            print(f"qubits={n_qubits}  layers={n_layers}  Var[dF/dtheta_0] = {var[i, j]:.3e}")

    # The 1-layer configs are excluded from the FIGURE (not the printout):
    # their variance is exactly zero for a structural reason, not a barren
    # plateau. With a single layer, conjugating Z_0 backwards through the
    # CNOT ring yields Z_1...Z_{n-1}, which acts trivially on qubit 0 -- so
    # theta_0 (a qubit-0 rotation) cannot influence <Z_0> at all: it lies
    # outside the observable's backward light cone. Exact zeros at 1e-33
    # would dominate a log axis and hide the actual decay.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    deep = [n_l for n_l in LAYERS if n_l >= 2]
    for i, n_qubits in enumerate(QUBITS):
        if n_qubits in (2, 4, 6, 8):
            ax1.semilogy(deep, var[i, 1:], marker="o", label=f"{n_qubits} qubits")
    ax1.set_xlabel("Layers")
    ax1.set_ylabel(r"Var[$\partial \langle Z_0 \rangle / \partial \theta_0$]")
    ax1.legend()
    for j, n_layers in enumerate(LAYERS):
        if n_layers in (2, 3, 4, 6):
            ax2.semilogy(QUBITS, var[:, j], marker="s", label=f"{n_layers} layers")
    ax2.set_xlabel("Qubits")
    ax2.legend()
    ax1.set_xticks(deep)
    ax2.set_xticks(QUBITS)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3, which="both")
    fig.suptitle(f"Gradient variance over {N_SAMPLES} random initialisations (log scale)")
    fig.tight_layout()
    out = RESULTS_DIR / "exp4_trainability.png"
    fig.savefig(out, dpi=150)
    print(f"Saved plot to {out}")


if __name__ == "__main__":
    run()
