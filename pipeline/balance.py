"""
Class-imbalance tools for Stage 3 (imported by stage3_train_classifier.py). Mouhamadou Maguette Sall, CS-4212

Two options (use ONE of them, not both, or the rare classes get pushed twice):
    make_weighted_sampler(...)  -> every batch sees the classes more evenly (oversampling the rare ones)
    ClassBalancedFocalLoss(...) -> the loss counts mistakes on rare / hard examples more (Cui et al. 2019 + Lin et al. 2017)
Both work with label smoothing 0.1, and the loss also accepts the soft targets that Mixup / CutMix make.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler


def class_counts(labels, n_classes):
    return np.bincount(np.asarray(labels), minlength=n_classes)


def make_weighted_sampler(labels, n_classes, power=0.5, num_samples=None, seed=42):
    """Each example is drawn with probability ~ 1 / count(its class) ** power.
    power = 1   : every class equally often (rare-class crops get repeated a lot -> can overfit them)
    power = 0.5 : halfway (square-root balancing), usually the safer choice. Default.
    num_samples : examples per epoch (default: the dataset size)."""
    labels = np.asarray(labels)
    counts = class_counts(labels, n_classes).astype(float)
    w_class = 1.0 / np.maximum(counts, 1) ** power
    w = w_class[labels]
    g = torch.Generator(); g.manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples or len(labels),
                                 replacement=True, generator=g)


def class_balanced_weights(counts, beta=0.999):
    """Cui et al. 2019: weight = (1 - beta) / (1 - beta ** n). Scaled so the weights average to 1."""
    counts = np.asarray(counts, dtype=float)
    eff = (1.0 - np.power(beta, np.maximum(counts, 1))) / (1.0 - beta)
    w = 1.0 / eff
    return w / w.mean()


class ClassBalancedFocalLoss(nn.Module):
    """Class-balanced focal loss with label smoothing.
    targets: class ids (LongTensor, shape [B]) or soft targets (FloatTensor, shape [B, C], e.g. from Mixup/CutMix).
    gamma = 0 gives plain class-weighted cross-entropy."""
    def __init__(self, counts, beta=0.999, gamma=2.0, smoothing=0.1):
        super().__init__()
        self.register_buffer("w", torch.tensor(class_balanced_weights(counts, beta), dtype=torch.float32))
        self.gamma, self.smoothing, self.n = gamma, smoothing, len(counts)

    def forward(self, logits, targets):
        logp = F.log_softmax(logits.float(), dim=1)
        if targets.dim() == 1:                                   # hard labels -> one-hot
            targets = F.one_hot(targets, self.n).float()
        if self.smoothing > 0:
            targets = targets * (1 - self.smoothing) + self.smoothing / self.n
        p = logp.exp()
        focal = (1 - p).pow(self.gamma) if self.gamma > 0 else 1.0
        loss = -(self.w[None, :] * focal * targets * logp).sum(1)
        return loss.mean()
