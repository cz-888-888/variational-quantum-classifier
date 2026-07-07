"""Exp3: parameter-shift vs backprop gradient check.

Builds the same circuit twice, differing only in diff_method, and
  1. verifies both gradient methods agree to < 1e-6 (they are both exact:
     parameter-shift is an identity for rotation gates, not an approximation),
  2. times a full gradient as the parameter count grows.

Parameter-shift is what real hardware requires — the gradient is assembled
from 2 extra circuit *executions per parameter* — while backprop needs access
to the simulator's state vector, a luxury that does not exist on hardware.
Saves results/exp3_gradients.png.

Run from the repo root:  python experiments/exp3_gradients.py
"""

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.circuits import make_circuit, n_circuit_parameters
from src.train import set_seed

N_QUBITS = 4
LAYERS = [1, 2, 3, 4, 5, 6]
CHECK_LAYERS = 3
REPS = 10
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def gradient(circuit, x, init_weights):
    """Full gradient of <Z_0> w.r.t. all circuit weights, via torch autograd.

    With diff_method="backprop" torch differentiates through the simulator's
    state vector; with "parameter-shift" PennyLane instead executes the
    circuit at theta +/- pi/2 for every parameter and combines the results.
    Same API, entirely different mechanics underneath.
    """
    weights = init_weights.clone().requires_grad_(True)
    circuit(x, weights).backward()
    return weights.grad.detach().numpy()


def time_gradient(circuit, x, init_weights):
    gradient(circuit, x, init_weights)  # warm-up (caching, graph setup)
    times = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        gradient(circuit, x, init_weights)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def run():
    RESULTS_DIR.mkdir(exist_ok=True)
    set_seed(0)
    # float64 throughout so the 1e-6 agreement check is not fighting
    # single-precision round-off.
    x = torch.rand(N_QUBITS, dtype=torch.float64) * np.pi

    # --- 1. correctness: both methods must give the same gradient ---
    shape = qml_shape(CHECK_LAYERS)
    w = torch.rand(*shape, dtype=torch.float64) * 2 * np.pi
    grads = {}
    for method in ["backprop", "parameter-shift"]:
        circuit, _ = make_circuit(N_QUBITS, CHECK_LAYERS, diff_method=method)
        grads[method] = gradient(circuit, x, w)
    max_diff = np.abs(grads["backprop"] - grads["parameter-shift"]).max()
    print(f"max |grad_backprop - grad_paramshift| = {max_diff:.2e}  "
          f"over {n_circuit_parameters(N_QUBITS, CHECK_LAYERS)} parameters")
    assert max_diff < 1e-6, "gradient methods disagree!"
    print("PASS: parameter-shift and backprop gradients agree (both are exact)")

    # --- 2. cost: time a full gradient as parameters grow ---
    timings = {"backprop": [], "parameter-shift": []}
    n_params = [n_circuit_parameters(N_QUBITS, layers) for layers in LAYERS]
    for layers in LAYERS:
        w = torch.rand(*qml_shape(layers), dtype=torch.float64) * 2 * np.pi
        for method in timings:
            circuit, _ = make_circuit(N_QUBITS, layers, diff_method=method)
            t = time_gradient(circuit, x, w)
            timings[method].append(t)
            print(f"layers={layers} ({3 * N_QUBITS * layers:3d} params)  "
                  f"{method:15s} {1e3 * t:8.2f} ms/gradient")

    fig, ax = plt.subplots(figsize=(7, 4))
    for method, marker in [("backprop", "o"), ("parameter-shift", "s")]:
        ax.plot(n_params, 1e3 * np.array(timings[method]), marker=marker, label=method)
    ax.set_xlabel("Number of circuit parameters")
    ax.set_ylabel("Time per full gradient (ms)")
    ax.set_title(f"Gradient cost vs parameter count ({N_QUBITS} qubits, simulator)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = RESULTS_DIR / "exp3_gradients.png"
    fig.savefig(out, dpi=150)
    print(f"Saved plot to {out}")


def qml_shape(n_layers):
    import pennylane as qml

    return qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=N_QUBITS)


if __name__ == "__main__":
    run()
