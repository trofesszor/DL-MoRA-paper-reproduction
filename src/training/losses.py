import torch
from torch import nn

from src.evaluation.metrics import get_dataset_spec


def build_loss(dataset_name, multi_label=None, num_classes=None):
    #pick CrossEntropy for single-label, BCEWithLogits for multi-label or 1-logit binary
    spec = get_dataset_spec(dataset_name)
    if multi_label is None and spec is not None:
        multi_label = spec.multi_label
    if num_classes is None and spec is not None:
        num_classes = spec.num_classes

    if multi_label or num_classes == 1:
        return nn.BCEWithLogitsLoss()
    return nn.CrossEntropyLoss()


def compute_loss(criterion, logits, labels):
    #match label type and shape before computing the loss
    if isinstance(criterion, nn.BCEWithLogitsLoss):
        target = labels.to(device=logits.device, dtype=logits.dtype)
        if logits.ndim == 2 and logits.shape[-1] == 1 and target.ndim == 1:
            target = target.unsqueeze(-1)
        elif logits.ndim == 1 and target.ndim == 2 and target.shape[-1] == 1:
            target = target.squeeze(-1)
        return criterion(logits, target)

    if isinstance(criterion, nn.CrossEntropyLoss):
        target = labels.to(device=logits.device, dtype=torch.long)
        if target.ndim == 2 and target.shape[-1] == 1:
            target = target.squeeze(-1)
        return criterion(logits, target)

    return criterion(logits, labels.to(device=logits.device))
