# Variational quantum classifier

Variational quantum circuits are the leading candidate model for near-term quantum machine
learning, but whether they can be *trained* efficiently — and whether they buy anything over
classical models of the same size — remains an open research question. This project implements a
variational quantum classifier (VQC) in PennyLane, trains it inside a standard PyTorch loop, and
investigates that question on two small benchmark datasets: an honest accuracy comparison against
parameter-matched classical baselines (exp1), optimizer behaviour on the quantum loss landscape
(exp2), parameter-shift gradient estimation — the method real hardware requires (exp3), and a
miniature demonstration of the barren-plateau trainability problem (exp4). The headline result is
deliberately candid: on these toy datasets the classical baselines match or beat the VQC, and the
interesting findings are about *why*, and about how the quantum model trains.

## Model

![VQC circuit](results/circuit.png)

- **Encoding** — angle encoding (`qml.AngleEmbedding`): feature xᵢ becomes an RY(xᵢ)
  rotation on qubit *i* (features pre-scaled to [0, π], one qubit per feature).
- **Ansatz** — `qml.StronglyEntanglingLayers`, 3 layers: per layer, a trainable
  Rot(α, β, γ) = RZ·RY·RZ on every qubit followed by a ring of CNOTs (visible above with
  increasing range per layer). The CNOTs are what entangle the qubits — without them the circuit
  factors into independent single-qubit rotations and the measured qubit could only ever see one
  feature.
- **Readout** — the expectation value ⟨Z₀⟩ ∈ [−1, 1] on qubit 0 is used directly as the logit:
  p(y=1|x) = σ(⟨Z₀⟩), trained with binary cross-entropy.
- **Hybrid integration** — the circuit is wrapped in `qml.qnn.TorchLayer`, so PyTorch's Adam/SGD
  and autograd treat it exactly like any `nn.Module` layer. Parameters: 3 × qubits × layers
  (18 for the 2-feature dataset, 36 for the 4-feature one).

**Datasets:** `make_moons` (n=200, noise=0.2, 2 features) and scikit-learn digits restricted to
3-vs-8 (~360 samples, PCA to 4 features). Fixed 70/30 stratified splits; scaler and PCA fit on
the training split only.

## Results

### Exp1 — VQC vs classical baselines (matched parameter budget)

Test accuracy, mean ± std over 5 seeds (each seed re-draws the split and every model's
initialisation). The MLP's hidden width is chosen so its parameter count matches the VQC's —
comparing a 36-parameter VQC against a 10k-parameter MLP would be meaningless.

| Dataset | Model | Params | Test accuracy |
|---|---|---|---|
| moons | VQC | 18 | 0.857 ± 0.017 |
| moons | logistic regression | 3 | 0.867 ± 0.028 |
| moons | MLP | 17 | 0.873 ± 0.017 |
| digits 3-vs-8 | VQC | 36 | 0.944 ± 0.006 |
| digits 3-vs-8 | logistic regression | 5 | 0.967 ± 0.007 |
| digits 3-vs-8 | MLP | 37 | 0.981 ± 0.008 |

![Exp1 benchmark](results/exp1_benchmark.png)

The classical baselines match or beat the VQC on both datasets. This is the expected honest
outcome: after preprocessing (PCA especially) these tasks are nearly linearly separable, so the
VQC's extra expressivity buys nothing, while its optimisation is harder — the bounded ⟨Z₀⟩ logit
yields weaker gradients than an unbounded classical logit. Expressivity is not the bottleneck on
toy data; trainability is.

### Exp2 — optimizer behaviour on the quantum loss landscape

![Exp2 optimizers](results/exp2_optimizers.png)

Adam (lr=0.05) and SGD at a 10× larger step (lr=0.5) converge equally fast and stably; SGD at
Adam's learning rate crawls and is far more seed-sensitive. Two takeaways. First, step size —
not adaptivity — was the bottleneck: on this small trigonometric landscape Adam's practical
advantage is learning-rate robustness, not a better trajectory. Second, all optimizers hit the
same loss floor (~0.45): because every parameter enters through sin/cos, the landscape has
bounded curvature (no cliffs — which is why lr=0.5 SGD is safe), and because the logit is capped
at |⟨Z₀⟩| ≤ 1, cross-entropy cannot fall below ≈0.31 even for a perfect classifier. The floor is
a property of the model, not the optimizer.

### Exp3 — parameter-shift vs backprop gradients

![Exp3 gradients](results/exp3_gradients.png)

For rotation gates the parameter-shift rule is exact: ∂⟨Z⟩/∂θ = ½[f(θ+π/2) − f(θ−π/2)], an
identity (not a finite difference) that follows from the output being a pure sinusoid in each
parameter. Measured agreement with backprop: max |Δ| ≈ 6 × 10⁻¹⁶ over 36 parameters — machine
precision. The cost profile is the point: backprop (one backward pass through the simulator's
state vector — a simulator-only luxury) is nearly flat in parameter count, while parameter-shift
needs 2 extra circuit *executions per parameter*, which is what physical hardware requires since
one cannot autodiff through a physical quantum state. On hardware, multiply by ~10³ shots per
execution: gradient cost is the central economics of training VQCs.

### Exp4 — trainability and barren plateaus

![Exp4 trainability](results/exp4_trainability.png)

Variance of ∂⟨Z₀⟩/∂θ₀ across 200 random initialisations, per circuit size. At every depth the
variance decays roughly exponentially with qubit count (~5×10⁻² at 2 qubits → ~10⁻⁴ at 8): a
miniature barren plateau (McClean et al. 2018). Random initialisation lands on an increasingly
flat landscape as width grows; on hardware, exponentially small gradients need exponentially many
shots to resolve, which is the core obstacle to scaling gradient-based quantum ML. The depth
dependence at these shallow sizes is noisy and non-monotonic — the clean McClean scaling is a
deep-circuit (2-design) limit, and specific (qubits, layers) pairs inherit quirks from the
ansatz's varying CNOT range.

A structural surprise: at exactly 1 layer the variance is *identically zero* (~10⁻³³, machine
zero), for every width. Conjugating Z₀ backwards through the single CNOT ring gives Z₁…Z_{n−1},
which acts trivially on qubit 0 — so θ₀ lies outside the observable's backward light cone and
cannot influence the output at all. A useful contrast: barren plateaus are gradients that are
exponentially small because the circuit scrambles too much; this is a gradient that is exactly
zero because the circuit connects too little. Trainability fails at both extremes.

## Discussion

**What worked.** The hybrid setup trains reliably: wrapped in `TorchLayer`, the VQC converges in
~10 epochs under Adam on both datasets with tight seed-to-seed variance, and the shared training
loop makes the three models directly comparable. Parameter-shift gradients match backprop to
machine precision, validating the use of the fast simulator path everywhere else.

**What didn't.** The VQC never beat the matched classical baselines — and small design choices
matter more than expected: the bounded logit caps confidence (visible as the exp2 loss floor),
and the exp4 light-cone artifact shows a shallow ansatz can silently disconnect parameters from
the measurement.

**Limitations.** 2–8 qubit circuits on toy datasets; exact state-vector simulation
(`default.qubit`) with no shot noise, no decoherence, and no hardware noise — real-device results
would be strictly worse; no hyperparameter search beyond the exp2 learning-rate comparison; test
sets of 60–108 samples, so accuracy differences of ~1 point are within noise. No claim of quantum
advantage is made or supported here.

## Reproduce

Python 3.11+. All experiments are seeded (numpy, torch, and PennyLane's torch-drawn parameters).

```bash
pip install -r requirements.txt
python experiments/exp1_benchmark.py    # accuracy table + results/exp1_benchmark.png  (~5 min)
python experiments/exp2_optimizers.py   # results/exp2_optimizers.png                  (~10 min)
python experiments/exp3_gradients.py    # gradient check + results/exp3_gradients.png  (~1 min)
python experiments/exp4_trainability.py # results/exp4_trainability.png                (~5 min)
python experiments/draw_circuit.py      # results/circuit.png
```

## References

- J. R. McClean, S. Boixo, V. N. Smelyanskiy, R. Babbush, H. Neven,
  *Barren plateaus in quantum neural network training landscapes*,
  Nature Communications 9, 4812 (2018).
- M. Schuld, A. Bocharov, K. Svore, N. Wiebe,
  *Circuit-centric quantum classifiers*, Physical Review A 101, 032308 (2020).
- V. Bergholm et al., *PennyLane: automatic differentiation of hybrid quantum-classical
  computations*, arXiv:1811.04968.
