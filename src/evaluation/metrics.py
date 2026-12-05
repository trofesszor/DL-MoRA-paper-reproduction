from dataclasses import dataclass

import torch
from torchmetrics.functional import accuracy, auroc, f1_score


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


def compute_metric(metric_name, logits, targets, num_classes=None, multi_label=None, threshold=0.5):
    #compute one metric from raw logits and targets (returns 0..1 float)
    logits = logits.detach().cpu().float()
    targets = targets.detach().cpu()

    num_classes, multi_label = _infer_task_info(logits, targets, num_classes, multi_label)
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
            val = auroc(torch.sigmoid(logits.view(-1)), targets.long().view(-1), task="binary")
        elif num_classes == 2:
            probs = torch.softmax(logits, dim=-1)[:, 1]   #prob of class 1
            val = auroc(probs, targets.long().view(-1), task="binary")
        else:
            probs = torch.softmax(logits, dim=-1)
            val = auroc(
                probs,
                targets.long().view(-1),
                task="multiclass",
                num_classes=num_classes,
            )
        return float(val.item())

    if key in ("f1_macro", "f1_score", "macro_f1", "f1_micro", "micro_f1", "f1_weighted", "f1"):
        if key in ("f1_micro", "micro_f1"):
            avg = "micro"
        elif key == "f1_weighted":
            avg = "weighted"
        else:
            avg = "macro"

        if multi_label:
            #apply sigmoid manually so logits in [0, 1] still work properly
            val = f1_score(
                torch.sigmoid(logits),
                targets.long(),
                task="multilabel",
                num_labels=num_classes,
                average=avg,
                threshold=threshold,
            )
        elif _is_single_logit_binary(logits, multi_label):
            val = f1_score(
                torch.sigmoid(logits.view(-1)),
                targets.long().view(-1),
                task="binary",
                threshold=threshold,
            )
        else:
            val = f1_score(
                logits,
                targets.long().view(-1),
                task="multiclass",
                num_classes=num_classes,
                average=avg,
            )
        return float(val.item())

    raise ValueError(
        f"Unsupported metric '{metric_name}'. "
        "Supported: accuracy, auroc, f1_macro, f1_score, f1_micro, f1_weighted."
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
    #compute all requested metrics and return them in a dict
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
