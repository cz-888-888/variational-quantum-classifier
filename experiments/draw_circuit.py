"""Render the 4-qubit, 3-layer VQC circuit to results/circuit.png (README figure).

Run from the repo root:  python experiments/draw_circuit.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pennylane as qml
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.circuits import make_circuit

N_QUBITS, N_LAYERS = 4, 3
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

circuit, _ = make_circuit(N_QUBITS, N_LAYERS)
shape = qml.StronglyEntanglingLayers.shape(n_layers=N_LAYERS, n_wires=N_QUBITS)
x = torch.zeros(N_QUBITS)
weights = torch.zeros(*shape)

# level="device" expands the templates into the actual gates (RY encoding,
# Rot rotations, CNOT ring) instead of two opaque template boxes.
fig, ax = qml.draw_mpl(circuit, level="device", decimals=None)(x, weights)
out = RESULTS_DIR / "circuit.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved circuit drawing to {out}")
