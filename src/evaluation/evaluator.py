import copy
import dataclasses
from dataclasses import dataclass

import torch
from torch.amp import autocast

from src.utils.logging import AverageMeter
from src.utils.seed import get_device

from .metrics import compute_metrics


@dataclass
class EvaluationConfig:
    dataset_name: str
    metrics: list[str]
    num_classes: int | None = None
    multi_label: bool | None = None
    threshold: float = 0.5
    return_predictions: bool = False
    device: str | None = None
    use_amp: bool = True


@dataclass
class EvaluationResult:
    metrics: dict[str, float]
    predictions: torch.Tensor | None
    targets: torch.Tensor | None


def _move_to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=(device.type == "cuda"))
    if hasattr(value, "to") and callable(value.to):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _move_to_device(v, device) for k, v in value.items()}
    return value


def move_batch_to_device(batch, device):
    #move all tensors (and BatchFeature inputs) in the batch to device
    if dataclasses.is_dataclass(batch) and not isinstance(batch, type):
        updates = {}
        for field in dataclasses.fields(batch):
            val = getattr(batch, field.name)
            moved = _move_to_device(val, device)
            if moved is not val:
                updates[field.name] = moved
        return dataclasses.replace(batch, **updates)

    if isinstance(batch, dict):
        return {k: _move_to_device(v, device) for k, v in batch.items()}

    cloned = copy.copy(batch)
    for attr, val in vars(batch).items():
        moved = _move_to_device(val, device)
        if moved is not val:
            setattr(cloned, attr, moved)
    return cloned


def extract_labels(batch):
    if hasattr(batch, "labels"):
        return batch.labels
    if isinstance(batch, dict) and "labels" in batch:
        return batch["labels"]
    raise AttributeError("Batch does not contain 'labels'.")


def extract_logits(output):
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, dict) and "logits" in output:
        return output["logits"]
    raise AttributeError("Model output does not contain 'logits'.")


def _get_model_device(model, requested_device):
    if requested_device is not None:
        return get_device(requested_device)
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError):
        return get_device(None)


class Evaluator:
    #evaluates a model on val/test dataloader without gradients

    def evaluate(self, model, dataloader, config):
        #run eval and return the metrics
        result, _ = self.evaluate_with_loss(model, dataloader, config, criterion=None)
        return result

    @torch.no_grad()
    def evaluate_with_loss(self, model, dataloader, config, criterion=None, loss_fn=None):
        #run eval and also compute average loss if criterion is given
        device = _get_model_device(model, config.device)
        if config.device is not None:
            model.to(device)

        model.eval()
        amp_enabled = bool(config.use_amp and device.type == "cuda")

        all_logits = []
        all_targets = []
        loss_meter = AverageMeter("val_loss")

        for batch in dataloader:
            batch_on_device = move_batch_to_device(batch, device)
            labels = extract_labels(batch_on_device)

            with autocast(device_type="cuda", enabled=amp_enabled):
                output = model(batch_on_device)
                logits = extract_logits(output)
                if criterion is not None:
                    if loss_fn is not None:
                        batch_loss = loss_fn(criterion, logits, labels)
                    else:
                        batch_loss = criterion(logits, labels)
                    loss_meter.update(batch_loss.item(), n=len(labels))

            all_logits.append(logits.detach().cpu())
            all_targets.append(labels.detach().cpu())

        if not all_logits:
            raise ValueError("Cannot evaluate on an empty dataloader.")

        logits_cat = torch.cat(all_logits, dim=0)
        targets_cat = torch.cat(all_targets, dim=0)

        metrics = compute_metrics(
            metric_names=config.metrics,
            logits=logits_cat,
            targets=targets_cat,
            dataset_name=config.dataset_name,
            num_classes=config.num_classes,
            multi_label=config.multi_label,
            threshold=config.threshold,
        )

        result = EvaluationResult(
            metrics=metrics,
            predictions=logits_cat if config.return_predictions else None,
            targets=targets_cat if config.return_predictions else None,
        )
        avg_loss = loss_meter.avg if criterion is not None and loss_meter.count > 0 else None
        return result, avg_loss
