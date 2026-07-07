"""Classical baselines with a parameter budget matched to the VQC.

Both output a single logit per sample, exactly like the VQC, so all three
models share the same training loop and loss.
"""

import torch


class LogisticRegression(torch.nn.Module):
    """Linear model: d+1 parameters."""

    def __init__(self, n_features: int):
        super().__init__()
        self.linear = torch.nn.Linear(n_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


class MLP(torch.nn.Module):
    """One hidden layer, tanh activation: (d+2)*h + 1 parameters."""

    def __init__(self, n_features: int, hidden: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_features, hidden),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def matched_mlp(n_features: int, target_params: int) -> MLP:
    """MLP whose parameter count approximately matches `target_params`.

    Solves (d+2)*h + 1 ~= target for the hidden width h.
    """
    hidden = max(1, round((target_params - 1) / (n_features + 2)))
    return MLP(n_features, hidden)
