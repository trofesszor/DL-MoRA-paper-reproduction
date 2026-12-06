from dataclasses import dataclass

import torch
from torchmetrics.functional import (
    accuracy,
    auroc,
    confusion_matrix,
    f1_score,
    precision,
    recall,
)


@dataclass
class DatasetSpec:
    name: str
    num_classes: int
    multi_label: bool
    primary_metric: str
    default_metrics: tuple[str, ...]


DATASET_SPECS = {
    "food101": DatasetSpec("food101", 101, False, "accuracy", ("accuracy",)),
    "hatememes": DatasetSpec("hatememes", 2, False, "auroc", ("auroc", "accuracy")),
    "mmimdb": DatasetSpec("mmimdb", 23, True, "f1_macro", ("f1_macro", "f1_micro")),
}

_DATASET_ALIASES = {
    "food101": "food101",
    "food-101": "food101",
    "food_101": "food101",
    "upmc-food101": "food101",
    "upmc_food101": "food101",
    "hatememes": "hatememes",
    "hateful_memes": "hatememes",
    "hateful-memes": "hatememes",
    "hateful memes": "hatememes",
    "mmimdb": "mmimdb",
    "mm-imdb": "mmimdb",
    "mm_imdb": "mmimdb",
}


def normalize_dataset_name(dataset_name):
    key = dataset_name.strip().lower()
    return _DATASET_ALIASES.get(key, key)


def get_dataset_spec(dataset_name):
    return DATASET_SPECS.get(normalize_dataset_name(dataset_name))


def _infer_task_info(logits, targets, num_classes, multi_label):
    if multi_label is None:
        multi_label = (
            logits.ndim == 2
            and targets.ndim == 2
            and logits.shape == targets.shape
            and logits.shape[-1] > 1
        )

    if num_classes is None:
        num_classes = int(logits.shape[-1]) if logits.ndim == 2 else 2

    return num_classes, multi_label


def _is_single_logit_binary(logits, multi_label):
    if multi_label:
        return False
    return logits.ndim == 1 or (logits.ndim == 2 and logits.shape[-1] == 1)


def compute_metric(
    metric_name,
    logits,
    targets,
    num_classes=None,
    multi_label=None,
    threshold=0.5,
):
    """Compute one metric from raw logits and targets."""
    logits = logits.detach().cpu().float()
    targets = targets.detach().cpu()

    num_classes, multi_label = _infer_task_info(
        logits, targets, num_classes, multi_label
    )
    key = metric_name.strip().lower()

    if key in ("accuracy", "acc", "top1_accuracy"):
        if multi_label:
            val = accuracy(
                torch.sigmoid(logits),
                targets.long(),
                task="multilabel",
                num_labels=num_classes,
                threshold=threshold,
            )
        elif _is_single_logit_binary(logits, multi_label):
            val = accuracy(
                torch.sigmoid(logits.view(-1)),
                targets.long().view(-1),
                task="binary",
                threshold=threshold,
            )
        else:
            val = accuracy(
                logits,
                targets.long().view(-1),
                task="multiclass",
                num_classes=num_classes,
            )
        return float(val.item())

    if key in ("auroc", "roc_auc"):
        if multi_label:
            val = auroc(
                torch.sigmoid(logits),
                targets.long(),
                task="multilabel",
                num_labels=num_classes,
                average="macro",
            )
        elif _is_single_logit_binary(logits, multi_label):
            val = auroc(
                torch.sigmoid(logits.view(-1)),
                targets.long().view(-1),
                task="binary",
            )
        elif num_classes == 2:
            probs = torch.softmax(logits, dim=-1)[:, 1]
            val = auroc(
                probs,
                targets.long().view(-1),
                task="binary",
            )
        else:
            probs = torch.softmax(logits, dim=-1)
            val = auroc(
                probs,
                targets.long().view(-1),
                task="multiclass",
                num_classes=num_classes,
            )
        return float(val.item())

    if key.startswith(("precision", "recall", "f1")) or key in (
        "macro_f1",
        "micro_f1",
    ):
        if key.startswith("precision"):
            metric_fn = precision
        elif key.startswith("recall"):
            metric_fn = recall
        else:
            metric_fn = f1_score

        if "micro" in key:
            average = "micro"
        elif "weighted" in key:
            average = "weighted"
        else:
            average = "macro"

        if multi_label:
            val = metric_fn(
                torch.sigmoid(logits),
                targets.long(),
                task="multilabel",
                num_labels=num_classes,
                average=average,
                threshold=threshold,
            )
        elif _is_single_logit_binary(logits, multi_label):
            val = metric_fn(
                torch.sigmoid(logits.view(-1)),
                targets.long().view(-1),
                task="binary",
                threshold=threshold,
            )
        else:
            val = metric_fn(
                logits,
                targets.long().view(-1),
                task="multiclass",
                num_classes=num_classes,
                average=average,
            )
        return float(val.item())

    if key in ("confusion_matrix", "confmat"):
        if multi_label:
            raise ValueError(
                "Confusion matrix is not supported for multi-label datasets."
            )

        if _is_single_logit_binary(logits, multi_label):
            predictions = (torch.sigmoid(logits.view(-1)) >= threshold).long()
            task = "binary"
        else:
            predictions = logits.argmax(dim=-1)
            task = "multiclass"

        matrix = confusion_matrix(
            predictions,
            targets.long().view(-1),
            task=task,
            num_classes=num_classes,
        )
        return matrix.tolist()

    raise ValueError(
        f"Unsupported metric '{metric_name}'. "
        "Supported: accuracy, auroc, precision_macro/micro/weighted, "
        "recall_macro/micro/weighted, f1_macro/micro/weighted, "
        "confusion_matrix."
    )


def compute_metrics(
    metric_names,
    logits,
    targets,
    dataset_name=None,
    num_classes=None,
    multi_label=None,
    threshold=0.5,
):
    """Compute all requested metrics and return them in a dictionary."""
    spec = get_dataset_spec(dataset_name) if dataset_name is not None else None

    if num_classes is None and spec is not None:
        num_classes = spec.num_classes

    if multi_label is None and spec is not None:
        multi_label = spec.multi_label

    if not metric_names:
        if spec is not None:
            metric_names = list(spec.default_metrics)
        else:
            raise ValueError("metric_names cannot be empty for an unknown dataset.")

    return {
        name: compute_metric(
            name,
            logits,
            targets,
            num_classes=num_classes,
            multi_label=multi_label,
            threshold=threshold,
        )
        for name in metric_names
    }
