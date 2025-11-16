
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        # logits: [B, C, D, H, W], targets: [B, D, H, W]
        num_classes = logits.shape[1]
        probs = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(targets.long(), num_classes=num_classes)  # [B, D, H, W, C]
        one_hot = one_hot.permute(0, 4, 1, 2, 3).float()

        dims = (0, 2, 3, 4)
        intersection = torch.sum(probs * one_hot, dims)
        cardinality = torch.sum(probs + one_hot, dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        loss = 1.0 - dice.mean()
        return loss

def classification_loss(logits, targets):
    return F.cross_entropy(logits, targets)

def domain_adversarial_loss(logits, domain_labels):
    return F.cross_entropy(logits, domain_labels)

def covariance_loss(features, domain_labels):
    """Simple covariance alignment loss between two domains in a batch.
    features: [B, C] normalized projections
    domain_labels: [B] 0 or 1
    """
    device = features.device
    domains = domain_labels.unique()
    if len(domains) < 2:
        return torch.tensor(0.0, device=device)

    covs = []
    for d in domains:
        mask = domain_labels == d
        f = features[mask]
        if f.shape[0] < 2:
            continue
        f = f - f.mean(dim=0, keepdim=True)
        cov = f.t() @ f / (f.shape[0] - 1)
        covs.append(cov)
    if len(covs) < 2:
        return torch.tensor(0.0, device=device)

    loss = 0.0
    for i in range(len(covs)):
        for j in range(i + 1, len(covs)):
            loss = loss + F.mse_loss(covs[i], covs[j])
    return loss / max(len(covs) * (len(covs) - 1) / 2, 1)

def supervised_contrastive_loss(features, labels, temperature=0.2):
    """Supervised contrastive loss with labels indicating class identity.
    features: [B, D] L2-normalized
    labels: [B]
    """
    device = features.device
    labels = labels.view(-1, 1)
    mask = torch.eq(labels, labels.t()).float().to(device)
    logits = features @ features.t() / temperature
    logits_max, _ = torch.max(logits, dim=1, keepdim=True)
    logits = logits - logits_max.detach()

    # mask-out self-contrast
    logits_mask = torch.ones_like(mask) - torch.eye(mask.shape[0], device=device)
    mask = mask * logits_mask

    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)

    mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-8)
    loss = -mean_log_prob_pos.mean()
    return loss
