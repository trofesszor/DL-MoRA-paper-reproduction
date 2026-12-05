from dataclasses import dataclass

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.evaluation import (
    EvaluationConfig,
    EvaluationResult,
    Evaluator,
    compute_metric,
    compute_metrics,
)


@dataclass
class MockMultimodalBatch:
    sample_ids: list[str]
    pixel_values: torch.Tensor
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor
    image_available: torch.Tensor
    text_available: torch.Tensor


@dataclass
class MockModelOutput:
    logits: torch.Tensor


class BatchListDataset(Dataset):
    def __init__(self, batches):
        self.batches = batches

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, idx):
        return self.batches[idx]


class SpyEvalModel(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.proj = nn.Linear(4, num_classes)
        self.saw_training_mode = []
        self.saw_grad_enabled = []

    def forward(self, batch):
        self.saw_training_mode.append(self.training)
        self.saw_grad_enabled.append(torch.is_grad_enabled())
        features = batch.pixel_values.mean(dim=(2, 3))
        pad = torch.zeros(features.shape[0], 1, device=features.device, dtype=features.dtype)
        logits = self.proj(torch.cat([features, pad], dim=-1))
        return MockModelOutput(logits=logits)


def passthrough_collate(items):
    return items[0]


def test_food101_multiclass_accuracy():
    logits = torch.zeros(4, 101)
    logits[0, 5] = 10.0
    logits[1, 10] = 10.0
    logits[2, 20] = 10.0
    logits[3, 99] = 10.0
    targets = torch.tensor([5, 10, 20, 0], dtype=torch.long)

    acc = compute_metric("accuracy", logits, targets, num_classes=101, multi_label=False)
    assert acc == pytest.approx(0.75, abs=1e-6)

    metrics = compute_metrics(["accuracy"], logits, targets, dataset_name="Food-101")
    assert metrics["accuracy"] == pytest.approx(0.75, abs=1e-6)


def test_hatememes_auroc_two_class_logits():
    logits = torch.tensor(
        [
            [5.0, -5.0],
            [2.0, -2.0],
            [-2.0, 2.0],
            [-5.0, 5.0],
        ]
    )
    targets = torch.tensor([0, 0, 1, 1], dtype=torch.long)

    metrics = compute_metrics(["auroc", "accuracy"], logits, targets, dataset_name="hatememes")
    assert metrics["auroc"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["accuracy"] == pytest.approx(1.0, abs=1e-6)


def test_hatememes_auroc_single_logit_binary():
    logits = torch.tensor([[-4.0], [-1.0], [1.5], [4.0]])
    targets = torch.tensor([0, 0, 1, 1], dtype=torch.long)

    score = compute_metric("auroc", logits, targets, num_classes=1, multi_label=False)
    acc = compute_metric("accuracy", logits, targets, num_classes=1, multi_label=False)
    assert score == pytest.approx(1.0, abs=1e-6)
    assert acc == pytest.approx(1.0, abs=1e-6)


def test_mmimdb_multilabel_f1_macro_and_micro():
    targets = torch.zeros(4, 23, dtype=torch.float32)
    for c in range(23):
        targets[c % 4, c] = 1.0

    logits = torch.where(targets > 0.5, torch.tensor(3.0), torch.tensor(-3.0))

    metrics = compute_metrics(
        ["f1_macro", "f1_score", "f1_micro"],
        logits,
        targets,
        dataset_name="MM-IMDb",
    )
    assert metrics["f1_macro"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["f1_score"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["f1_micro"] == pytest.approx(1.0, abs=1e-6)


def test_mmimdb_multilabel_logits_inside_unit_interval_use_sigmoid():
    #make sure logits in [0, 1] still go through sigmoid
    targets = torch.ones(2, 3, dtype=torch.float32)
    logits = torch.full((2, 3), 0.2)

    score = compute_metric("f1_macro", logits, targets, num_classes=3, multi_label=True)
    assert score == pytest.approx(1.0, abs=1e-6)


def test_unsupported_metric_raises():
    with pytest.raises(ValueError, match="Unsupported metric"):
        compute_metric("nonexistent_metric", torch.randn(4, 2), torch.tensor([0, 1, 0, 1]))


def test_evaluator_enforces_eval_mode_no_grad_and_sample_ordering():
    torch.manual_seed(0)
    b1 = MockMultimodalBatch(
        sample_ids=["s0", "s1"],
        pixel_values=torch.randn(2, 3, 8, 8),
        input_ids=torch.ones(2, 10, dtype=torch.long),
        attention_mask=torch.ones(2, 10, dtype=torch.long),
        labels=torch.tensor([0, 1], dtype=torch.long),
        image_available=torch.tensor([True, False]),
        text_available=torch.tensor([True, True]),
    )
    b2 = MockMultimodalBatch(
        sample_ids=["s2", "s3", "s4"],
        pixel_values=torch.randn(3, 3, 8, 8),
        input_ids=torch.ones(3, 10, dtype=torch.long),
        attention_mask=torch.ones(3, 10, dtype=torch.long),
        labels=torch.tensor([1, 0, 1], dtype=torch.long),
        image_available=torch.tensor([True, True, False]),
        text_available=torch.tensor([False, True, True]),
    )
    loader = DataLoader(BatchListDataset([b1, b2]), batch_size=1, shuffle=False, collate_fn=passthrough_collate)

    model = SpyEvalModel(num_classes=2)
    model.train()

    evaluator = Evaluator()
    config = EvaluationConfig(
        dataset_name="hatememes",
        metrics=["auroc", "accuracy"],
        return_predictions=True,
        device="cpu",
    )
    result = evaluator.evaluate(model, loader, config)

    assert isinstance(result, EvaluationResult)
    assert all(not mode for mode in model.saw_training_mode)
    assert all(not grad for grad in model.saw_grad_enabled)
    assert set(result.metrics.keys()) == {"auroc", "accuracy"}
    assert 0.0 <= result.metrics["auroc"] <= 1.0
    assert 0.0 <= result.metrics["accuracy"] <= 1.0
    assert result.predictions is not None
    assert result.targets is not None
    assert result.predictions.shape == (5, 2)
    assert torch.equal(result.targets, torch.tensor([0, 1, 1, 0, 1], dtype=torch.long))

    config_no_preds = EvaluationConfig(
        dataset_name="hatememes",
        metrics=["accuracy"],
        return_predictions=False,
        device="cpu",
    )
    result_no_preds = evaluator.evaluate(model, loader, config_no_preds)
    assert result_no_preds.predictions is None
    assert result_no_preds.targets is None


def test_evaluator_empty_loader_raises():
    empty_loader = DataLoader(BatchListDataset([]), batch_size=1, collate_fn=passthrough_collate)
    model = SpyEvalModel(num_classes=2)
    with pytest.raises(ValueError, match="empty dataloader"):
        Evaluator().evaluate(
            model,
            empty_loader,
            EvaluationConfig(dataset_name="hatememes", metrics=["accuracy"], device="cpu"),
        )
