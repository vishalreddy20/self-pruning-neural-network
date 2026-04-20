# Self-Pruning Neural Network — CIFAR-10

A PyTorch implementation of a self-pruning MLP that jointly learns **what to classify** and **which weights to prune** — in a single end-to-end training run.

## How It Works

Each linear layer is replaced by a `PrunableLinear` layer that holds an extra
parameter tensor `gate_scores`. During the forward pass:

```
gates          = sigmoid(gate_scores)        ← learned binary mask
pruned_weights = weight * gates
output         = F.linear(x, pruned_weights, bias)
```

The loss function has two terms:

```
total_loss = CrossEntropy(logits, labels)  +  λ · Σ sigmoid(gate_scores)
```

The L1 penalty on sigmoid gates drives unused connections to **exact zero** —
unlike L2 regularisation, which only shrinks values asymptotically.

## Setup

```powershell
py -3.12 -m pip install -r requirements.txt
```

## Run

```powershell
py -3.12 solution.py
```

Training sweeps λ ∈ {0.0001, 0.005, 0.05}. Each λ trains a fresh model.

## Outputs

| File | Description |
|------|-------------|
| `gate_distribution.png` | Bimodal gate histogram (λ=0.005) |
| `training_curves.png` | CE + sparsity loss vs epoch |
| `sparsity_curve.png` | % pruned gates per epoch |
| `accuracy_comparison.png` | Bar chart of accuracy per λ |
| `results.json` | Machine-readable results |
| `report.md` | Auto-filled analysis report |

## Architecture

```
Input (3072)
    └─► PrunableLinear(3072 → 512) → ReLU → Dropout(0.3)
    └─► PrunableLinear(512  → 256) → ReLU → Dropout(0.3)
    └─► PrunableLinear(256  →  10)
```

## Key Design Decisions

- **`gate_scores` as `nn.Parameter`** — autograd tracks gradients automatically
- **`F.linear` not raw matmul** — correct for all batch shapes
- **`model.modules()` not `model.children()`** — finds nested `PrunableLinear` layers
- **Three separate fresh models** — isolates the effect of λ
- **`detach().cpu().numpy()`** before passing tensors to matplotlib
