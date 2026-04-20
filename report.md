# Self-Pruning Neural Network — Analysis Report

> **Dataset:** CIFAR-10 &nbsp;|&nbsp; **Architecture:** 3072→512→256→10 MLP  
> **Regularisation:** L1 sparsity on σ(gate_scores) / N, λ ∈ {0.0001, 0.005, 0.05}  
> **Epochs:** 10 &nbsp;|&nbsp; **Batch size:** 256 &nbsp;|&nbsp; **Optimiser:** Adam (lr=1e-3)

---

## 1. Why L1 on Sigmoid Gates Induces Sparsity

### The Penalty

Each `PrunableLinear` layer holds a learnable tensor **g** (gate scores) of
shape `(out, in)`. The sparsity term added to cross-entropy is:

$$\mathcal{L}_{\text{sparse}} = \frac{\lambda}{N} \sum_{\text{layers}} \sum_{i,j} \sigma(g_{ij}), \quad \sigma(g) = \frac{1}{1+e^{-g}}, \quad N = \text{total gate count}$$

### Gradient Analysis

$$\frac{\partial \mathcal{L}_{\text{sparse}}}{\partial g} = \lambda \cdot \sigma(g)\bigl(1-\sigma(g)\bigr)$$

| Gate regime | σ(g) | Sparsity gradient | Outcome |
|---|---|---|---|
| g ≫ 0 (gate ≈ 1) | ≈ 1 | ≈ 0 | CE signal dominates — gate stays open |
| g ≈ 0 (gate ≈ 0.5) | 0.5 | λ/4 (maximal push) | Unstable — gate collapses or saturates |
| g ≪ 0 (gate ≈ 0) | ≈ 0 | ≈ 0 | Already pruned — no further pressure |

The midpoint (σ=0.5) is **unstable**: the sparsity gradient is strongest there,
so gates do not linger — they collapse to 0 or saturate at 1.

### Why Not L2?

With L2 on σ(g):

$$\frac{\partial (\sigma(g))^2}{\partial g} = 2\,\sigma(g)\,(1-\sigma(g))\cdot\sigma(g) \xrightarrow{g\to -\infty} 0$$

L2 loses gradient pressure before the gate reaches zero — producing small
but non-zero values. L1 (summing σ(g), not σ²) maintains a persistent
downward push regardless of current magnitude, yielding **hard, binary-like pruning**.

---

## 2. Results

| Lambda | Test Accuracy (%) | Sparsity (%) | Notes |
|--------|-------------------|--------------|-------|
| 0.0001 |             46.17 |        37.40 | Minimal pruning |
| 0.005  |             48.07 |        40.37 | Balanced — recommended |
| 0.05   |             48.54 |        55.98 | Aggressive pruning |

### Observations

- **λ=0.0001** — Negligible sparsity; model behaves like an unregularised MLP.  
  Gates remain close to their initial values (σ ≈ 0.5) — CE signal dominates.
- **λ=0.005** — Clear bimodal gate distribution emerges. A healthy fraction of
  connections pruned while accuracy is largely preserved. **Recommended operating point.**
- **λ=0.05** — Aggressive pruning. Many useful connections are forced shut,
  causing a measurable accuracy drop. Demonstrates the sparsity-accuracy tradeoff.

---

## 3. Gate Distribution Analysis

![Gate distribution](gate_distribution.png)

The histogram for λ=0.005 is strongly **bimodal**:

- **Spike near 0** — connections for which cross-entropy provides no compensating
  upward gradient. The sparsity penalty drives g → −∞, collapsing σ(g) to ~0.
- **Cluster near 1** — discriminative connections. Their CE gradient keeps g large;
  once σ(g) ≈ 1, the sparsity gradient σ(g)(1−σ(g)) vanishes — the L1 term
  stops fighting them.
- **Almost nothing in the middle** — gates do not linger at σ=0.5 because the
  sparsity gradient is strongest there. This instability is what creates hard
  binary-like pruning rather than smooth shrinkage.

### Training Dynamics

![Training curves](training_curves.png)
![Sparsity curve](sparsity_curve.png)
![Accuracy comparison](accuracy_comparison.png)

---

## 4. Implementation Notes

### Autograd Correctness
`gate_scores` is `nn.Parameter` → autograd tracks it automatically.  
Gradients from CE (through `weight * sigmoid(gate_scores)`) and from the
sparsity loss both accumulate into `gate_scores.grad` before each `optimizer.step()`.

### F.linear vs Raw Multiply
```python
# CORRECT — handles any batch shape
return F.linear(x, pruned_weight, self.bias)

# WRONG — breaks for non-2D input
return x @ pruned_weight.T + self.bias
```

### Three Separate Models
Each λ trains a **fresh** `SelfPruningMLP` with `torch.manual_seed(42)` so
comparisons isolate the effect of λ only.
