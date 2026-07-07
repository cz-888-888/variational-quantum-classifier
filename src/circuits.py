"""QNode definitions: angle encoding + StronglyEntanglingLayers ansatz.

The circuit is a function f(x, theta) = <Z_0> in [-1, 1]:
  1. AngleEmbedding writes the classical features into qubit rotation angles.
  2. StronglyEntanglingLayers applies trainable rotations + CNOT entanglers.
  3. The expectation value of Pauli-Z on qubit 0 is the model output.
"""

import pennylane as qml


def make_circuit(n_qubits: int, n_layers: int, diff_method: str = "best"):
    """Build a torch-interfaced QNode and its trainable weight shapes.

    Returns (qnode, weight_shapes), ready to be wrapped in qml.qnn.TorchLayer.
    diff_method: "best" (backprop on default.qubit) or "parameter-shift"
    (what real hardware requires; used in exp3).
    """
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(inputs, weights):
        # Encode: feature x_i becomes an RY(x_i) rotation on qubit i.
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        # Process: n_layers of trainable single-qubit rotations + ring of CNOTs.
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        # Read out a single scalar in [-1, 1].
        return qml.expval(qml.PauliZ(0))

    weight_shapes = {
        "weights": qml.StronglyEntanglingLayers.shape(
            n_layers=n_layers, n_wires=n_qubits
        )
    }
    return circuit, weight_shapes


def n_circuit_parameters(n_qubits: int, n_layers: int) -> int:
    """Trainable parameter count of the ansatz: n_layers * n_qubits * 3."""
    shape = qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=n_qubits)
    total = 1
    for dim in shape:
        total *= dim
    return total
