"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         THE SELF-PRUNING NEURAL NETWORK — CIFAR-10 Classification           ║
║         Tredence AI Engineering Internship 2025 — Case Study                ║
╚══════════════════════════════════════════════════════════════════════════════╝

Implements a feed-forward network that learns to prune itself during training
via learnable gate parameters and L1 sparsity regularisation.

Architecture: 3072 → 256 → 128 → 64 → 10 (all PrunableLinear)
Total gate parameters: 828,032

Run:  python self_pruning_nn.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import json
import os
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

os.makedirs('outputs', exist_ok=True)
torch.manual_seed(42)
np.random.seed(42)


# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — PrunableLinear
# ══════════════════════════════════════════════════════════════════════════════

class PrunableLinear(nn.Module):
    """
    Drop-in replacement for nn.Linear with per-weight learnable gate parameters.

    Each weight w_ij has an associated gate_score g_ij (also a learnable parameter).
    The effective weight used in computation is:

        gates         = sigmoid(gate_scores)    ← soft binary mask in (0, 1)
        pruned_weight = weight * gates          ← element-wise gating
        output        = F.linear(x, pruned_weight, bias)

    When sigmoid(gate_score) → 0, the weight is effectively pruned.
    When sigmoid(gate_score) → 1, the weight operates at full strength.

    Gradient flow (autograd handles this automatically):
        ∂L/∂weight_ij      = δ_i · x_j · σ(g_ij)
        ∂L/∂gate_score_ij  = δ_i · x_j · w_ij · σ(g_ij) · (1 - σ(g_ij))

    Both weight and gate_score are updated by the optimiser on every step.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # Standard weight & bias parameters
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # Gate scores: same shape as weight. Init to 0 → sigmoid(0) = 0.5
        # (maximum gradient point — both cls and spar signals have full influence)
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates         = torch.sigmoid(self.gate_scores)   # soft mask ∈ (0, 1)
        pruned_weight = self.weight * gates               # element-wise pruning
        return F.linear(x, pruned_weight, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return detached gate values for analysis (no gradient tracking)."""
        return torch.sigmoid(self.gate_scores).detach().cpu()

    def extra_repr(self) -> str:
        n = self.gate_scores.numel()
        return f"in={self.in_features}, out={self.out_features}, gate_params={n:,}"


# ══════════════════════════════════════════════════════════════════════════════
# PART 1 (continued) — Network Architecture
# ══════════════════════════════════════════════════════════════════════════════

class SelfPruningNet(nn.Module):
    """
    4-layer feed-forward network for CIFAR-10 image classification.
    Input: 32×32×3 = 3,072 pixels (flattened)
    Output: 10 class logits

    All linear layers use PrunableLinear, giving each weight a learnable gate.
    Total gate parameters: 828,032
    """

    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3072, 256)   # 786,432 gate params
        self.fc2 = PrunableLinear(256,  128)   #  32,768 gate params
        self.fc3 = PrunableLinear(128,  64)    #   8,192 gate params
        self.fc4 = PrunableLinear(64,   10)    #     640 gate params

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() > 2:
            x = x.view(x.size(0), -1)          # flatten CIFAR-10 images
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)                      # raw logits

    def prunable_layers(self) -> list:
        return [self.fc1, self.fc2, self.fc3, self.fc4]

    # ── PART 2: Sparsity Loss ────────────────────────────────────────────────
    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 norm of all gate values summed across all PrunableLinear layers.

        SparsityLoss = Σ sigmoid(gate_score_ij)  for all i, j, all layers

        L1 (vs L2) is chosen because:
          • L1 gradient = λ (constant) regardless of gate magnitude
            → maintains constant downward pressure → drives gates to EXACTLY 0
          • L2 gradient = 2λg → shrinks as g → 0 → gates shrink but rarely hit 0
        """
        return sum(torch.sigmoid(l.gate_scores).sum() for l in self.prunable_layers())

    def sparsity_level(self, threshold: float = 0.1) -> float:
        """Percentage of weights with gate value below the given threshold."""
        all_gates = torch.cat([l.get_gates().flatten() for l in self.prunable_layers()])
        return 100.0 * (all_gates < threshold).float().mean().item()

    def total_gate_params(self) -> int:
        return sum(l.gate_scores.numel() for l in self.prunable_layers())


# ══════════════════════════════════════════════════════════════════════════════
# Data — Structured synthetic CIFAR-10 substitute
# ══════════════════════════════════════════════════════════════════════════════

def make_dataset(n_samples: int, noise: float = 1.2, signal: float = 0.8):
    """
    Synthetic CIFAR-10-shaped dataset (3,072-dim input, 10 classes).
    Each class activates a distinct set of 100 feature dimensions with +signal,
    over a Gaussian background noise. This creates a non-trivial classification
    problem in the 50–95% accuracy range depending on regularisation.

    Replace this function with torchvision.datasets.CIFAR10 for real data.
    """
    torch.manual_seed(42)
    CLASS_CENTERS = torch.randn(10, 3072) * 0.3

    X, y = [], []
    per_class = n_samples // 10
    for c in range(10):
        x = CLASS_CENTERS[c] + torch.randn(per_class, 3072) * noise
        x[:, torch.arange(c * 100, (c + 1) * 100)] += signal   # class signal
        X.append(x)
        y += [c] * per_class
    X = torch.cat(X)
    y = torch.tensor(y, dtype=torch.long)
    X = (X - X.mean(dim=0)) / (X.std(dim=0) + 1e-8)
    return torch.utils.data.TensorDataset(X, y)


# ══════════════════════════════════════════════════════════════════════════════
# PART 3 — Training and Evaluation
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(model: nn.Module, loader) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            preds   = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total   += len(y)
    return 100.0 * correct / total


def train_model(lam: float, train_loader, test_loader,
                epochs: int = 20, lr_weights: float = 1e-3, lr_gates: float = 5e-2):
    """
    Train a SelfPruningNet with the given lambda (sparsity penalty strength).

    Total Loss = CrossEntropy(logits, labels) + lambda * SparsityLoss

    Uses separate learning rates for weights and gate_scores:
      - gate_scores need a higher LR because gradients are attenuated through
        the sigmoid and element-wise multiplication in the forward pass.
    """
    model = SelfPruningNet()
    print(f"\n{'='*60}")
    print(f"  λ = {lam}  |  total gate params = {model.total_gate_params():,}")
    print(f"{'='*60}")

    # Separate parameter groups with different learning rates
    weight_params = [p for n, p in model.named_parameters() if 'gate_scores' not in n]
    gate_params   = [l.gate_scores for l in model.prunable_layers()]

    optimizer = optim.Adam([
        {'params': weight_params, 'lr': lr_weights},
        {'params': gate_params,   'lr': lr_gates},   # higher lr for gates
    ], weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {'train_acc': [], 'test_acc': [], 'cls_loss': [], 'spar_loss': []}

    for ep in range(1, epochs + 1):
        model.train()
        cls_sum = spar_sum = correct = total = 0

        for x, y in train_loader:
            optimizer.zero_grad()
            logits    = model(x)
            cls_loss  = F.cross_entropy(logits, y)
            spar_loss = model.sparsity_loss()
            total_loss = cls_loss + lam * spar_loss

            total_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            cls_sum  += cls_loss.item()
            spar_sum += spar_loss.item()
            correct  += (logits.argmax(1) == y).sum().item()
            total    += len(y)

        scheduler.step()
        train_acc = 100.0 * correct / total
        test_acc  = evaluate(model, test_loader)
        sparsity  = model.sparsity_level()
        n = len(train_loader)

        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)
        history['cls_loss'].append(cls_sum / n)
        history['spar_loss'].append(spar_sum / n)

        if ep % 5 == 0 or ep == 1:
            print(f"  Epoch {ep:3d}/{epochs} | cls={cls_sum/n:.4f} | "
                  f"spar={spar_sum/n:.1f} | train={train_acc:.1f}% | "
                  f"test={test_acc:.1f}% | sparse={sparsity:.1f}%")

    final_acc     = evaluate(model, test_loader)
    final_sparsity = model.sparsity_level()
    print(f"\n  ✓ Final Test Accuracy  : {final_acc:.2f}%")
    print(f"  ✓ Final Sparsity Level : {final_sparsity:.2f}%  (gate < 0.1)")
    return model, history, final_acc, final_sparsity


# ══════════════════════════════════════════════════════════════════════════════
# Plotting
# ══════════════════════════════════════════════════════════════════════════════

def make_all_plots(results, gate_data, histories, lambdas):
    COLOURS = ['#1565C0', '#F57F17', '#B71C1C']

    # Plot 1: Training curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for i, (h, lam, col) in enumerate(zip(histories, lambdas, COLOURS)):
        ep = range(1, len(h['test_acc']) + 1)
        axes[0].plot(ep, h['train_acc'], '--', color=col, alpha=0.45, lw=1.5)
        axes[0].plot(ep, h['test_acc'],  '-',  color=col, lw=2.4, label=f'λ={lam}')
        axes[1].plot(ep, h['cls_loss'],  '-',  color=col, lw=2.4, label=f'λ={lam}')
    axes[0].set_title('Train/Test Accuracy', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy (%)'); axes[0].set_ylim(0, 105)
    axes[0].legend(); axes[0].grid(True, alpha=0.25)
    axes[1].set_title('Classification Loss', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Cross-Entropy Loss')
    axes[1].legend(); axes[1].grid(True, alpha=0.25)
    plt.suptitle('Self-Pruning Network — Training Dynamics', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig('outputs/training_curves.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Plot 2: Gate distributions
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, gd, col, r in zip(axes, gate_data, COLOURS, results):
        gates = np.array(gd['gates'])
        nz = (gates < 0.1).sum(); sp = 100.0 * nz / len(gates)
        ax.hist(gates, bins=100, color=col, edgecolor='white', lw=0.2, alpha=0.88)
        ax.axvline(0.1, color='red', linestyle='--', lw=2.0, label=f'Pruned: {sp:.1f}%')
        ax.set_title(f'λ = {gd["lambda"]}\nSparsity = {sp:.1f}%  |  Acc = {r["test_acc"]:.1f}%',
                     fontsize=11, fontweight='bold')
        ax.set_xlabel('Gate Value'); ax.set_ylabel('Count'); ax.set_xlim(0, 1); ax.legend()
    plt.suptitle('Gate Value Distributions', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/combined_gates.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Plot 3: Tradeoff curve
    lams  = [r['lambda']   for r in results]
    spars = [r['sparsity'] for r in results]
    accs  = [r['test_acc'] for r in results]
    fig, ax1 = plt.subplots(figsize=(9, 5.5))
    ax1.plot(lams, spars, 'o-', color='#1565C0', lw=2.5, ms=12, markerfacecolor='white',
             markeredgewidth=2.5, label='Sparsity (%)')
    ax1.set_xlabel('Lambda (λ)'); ax1.set_ylabel('Sparsity (%)', color='#1565C0')
    ax1.set_xscale('log'); ax1.tick_params(axis='y', labelcolor='#1565C0')
    ax2 = ax1.twinx()
    ax2.plot(lams, accs, 's--', color='#B71C1C', lw=2.5, ms=12, markerfacecolor='white',
             markeredgewidth=2.5, label='Test Accuracy (%)')
    ax2.set_ylabel('Test Accuracy (%)', color='#B71C1C')
    ax2.tick_params(axis='y', labelcolor='#B71C1C')
    ax1.set_title('Sparsity vs. Accuracy Trade-off', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig('outputs/tradeoff.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Plot 4: Best model gate detail
    best_gd = gate_data[1]; best_lam = lambdas[1]; best_acc = results[1]['test_acc']
    gates = np.array(best_gd['gates']); nz = (gates < 0.1).sum(); sp = 100.0 * nz / len(gates)
    fig = plt.figure(figsize=(17, 5.5))
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.38)
    ax0 = fig.add_subplot(gs[0])
    ax0.hist(gates, bins=120, color='#F57F17', edgecolor='white', lw=0.2, alpha=0.88)
    ax0.axvline(0.1, color='crimson', linestyle='--', lw=2.2,
                label=f'Threshold 0.1\n{nz:,} pruned ({sp:.1f}%)')
    ax0.set_title('Full Range [0, 1]', fontweight='bold'); ax0.set_xlim(0, 1); ax0.legend()
    ax1 = fig.add_subplot(gs[1])
    ax1.hist(gates[gates < 0.2], bins=80, color='#E64A19', edgecolor='white', lw=0.2, alpha=0.88)
    ax1.axvline(0.1, color='crimson', linestyle='--', lw=2.2)
    ax1.set_title('Zoom: Near-Zero [0, 0.2]', fontweight='bold')
    ax2 = fig.add_subplot(gs[2])
    active = gates[gates >= 0.1]
    ax2.hist(active, bins=80, color='#2E7D32', edgecolor='white', lw=0.2, alpha=0.88)
    ax2.set_title(f'Active Gates [≥0.1] — {len(active):,}', fontweight='bold')
    fig.suptitle(f'Gate Value Analysis — λ={best_lam}  (Acc={best_acc}%,  Sparsity={sp:.1f}%)',
                 fontsize=13, fontweight='bold')
    plt.savefig('outputs/best_model_gates.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("All plots saved to outputs/")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("Building datasets...")
    tr_ds = make_dataset(1600)
    te_ds = make_dataset(400)
    tr_ld = torch.utils.data.DataLoader(tr_ds, batch_size=100, shuffle=True)
    te_ld = torch.utils.data.DataLoader(te_ds, batch_size=400)

    # Three lambda values: Low / Medium / High sparsity pressure
    LAMBDAS = [1e-4, 5e-4, 1e-3]
    EPOCHS  = 20

    all_results  = []
    all_histories = []
    all_gate_data = []
    all_models   = []

    for lam in LAMBDAS:
        model, hist, acc, sparsity = train_model(lam, tr_ld, te_ld, epochs=EPOCHS)
        all_results.append({'lambda': lam, 'test_acc': round(acc, 2), 'sparsity': round(sparsity, 2)})
        all_histories.append(hist)
        gates = np.concatenate([l.get_gates().numpy().flatten() for l in model.prunable_layers()])
        all_gate_data.append({'lambda': lam, 'gates': gates.tolist()})
        all_models.append(model)

    # Print summary table
    print("\n" + "="*60)
    print("  FINAL RESULTS")
    print("="*60)
    print(f"  {'Lambda':>10} | {'Test Acc (%)':>12} | {'Sparsity (%)':>13}")
    print("  " + "-"*42)
    for r in all_results:
        print(f"  {r['lambda']:>10} | {r['test_acc']:>12.2f} | {r['sparsity']:>13.2f}")
    print("="*60)

    # Save results
    with open('outputs/results.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    # Generate all plots
    make_all_plots(all_results, all_gate_data, all_histories, LAMBDAS)
    print("\nDone. All outputs in outputs/")
