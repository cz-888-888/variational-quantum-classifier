"""VQC wrapped as a torch.nn.Module via qml.qnn.TorchLayer.

The module maps a feature batch (B, n_qubits) to logits (B,). The circuit's
<Z_0> expectation in [-1, 1] is used directly as the logit, so
p(y=1|x) = sigmoid(<Z_0>) and training uses BCEWithLogitsLoss like any
classical model — this is the hybrid quantum-classical loop: PyTorch owns
the optimizer and loss, PennyLane owns the circuit and its gradients.
"""

import pennylane as qml
import torch

from .circuits import make_circuit, n_circuit_parameters


class VQC(torch.nn.Module):
    def __init__(self, n_qubits: int, n_layers: int, diff_method: str = "best"):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        circuit, weight_shapes = make_circuit(n_qubits, n_layers, diff_method)
        # TorchLayer registers `weights` as an nn.Parameter (default init:
        # uniform in [0, 2*pi), drawn from torch's global RNG, so seeding
        # torch makes initialisation reproducible).
        self.qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.qlayer(x)

    @property
    def n_parameters(self) -> int:
        return n_circuit_parameters(self.n_qubits, self.n_layers)
