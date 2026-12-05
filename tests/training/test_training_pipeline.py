import json
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import BatchFeature

from src.evaluation import EvaluationConfig, Evaluator, move_batch_to_device
from src.training import (
    Trainer,
    TrainingConfig,
    TrainingResult,
    build_loss,
    build_optimizer,
    build_scheduler,
    compute_loss,
)
from src.utils import load_checkpoint, save_checkpoint, set_seed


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


class MockMoRAModel(nn.Module):
    def __init__(self, num_classes: int, hidden_dim: int = 16):
        super().__init__()
        self.vision_backbone = nn.Linear(3, hidden_dim)
        self.text_backbone = nn.Linear(8, hidden_dim)
        for p in self.vision_backbone.parameters():
            p.requires_grad_(False)
        for p in self.text_backbone.parameters():
            p.requires_grad_(False)

        self.adapter = nn.Linear(hidden_dim * 2, hidden_dim)
        self.cls_head = nn.Linear(hidden_dim, num_classes)

    def forward(self, batch):
        img_feat = self.vision_backbone(batch.pixel_values.mean(dim=(2, 3)))
        txt_feat = self.text_backbone(batch.input_ids.float())
        fused = torch.cat([img_feat, txt_feat], dim=-1)
        hidden = torch.relu(self.adapter(fused))
        logits = self.cls_head(hidden)
        return MockModelOutput(logits=logits)

    def get_trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def get_parameter_counts(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}


class SyntheticMultimodalDataset(Dataset):
    def __init__(self, num_samples: int, num_classes: int, multi_label: bool = False, seed: int = 0):
        gen = torch.Generator().manual_seed(seed)
        self.num_samples = num_samples

        if multi_label:
            self.labels = (torch.rand(num_samples, num_classes, generator=gen) > 0.6).float()
            for c in range(min(num_classes, num_samples)):
                self.labels[c, c] = 1.0
            signal = self.labels[:, :3] if num_classes >= 3 else self.labels
            self.pixels = torch.randn(num_samples, 3, 4, 4, generator=gen) * 0.2
            self.pixels[:, : signal.shape[1], :, :] += signal.unsqueeze(-1).unsqueeze(-1)
        else:
            self.labels = torch.arange(num_samples) % max(2, num_classes)
            self.pixels = torch.randn(num_samples, 3, 4, 4, generator=gen) * 0.2
            for i in range(num_samples):
                cls = int(self.labels[i].item())
                self.pixels[i, cls % 3] += 2.0 * (1 + cls // 3)

        self.input_ids = torch.randn(num_samples, 8, generator=gen)
        self.attention_mask = torch.ones(num_samples, 8, dtype=torch.long)
        self.image_available = torch.ones(num_samples, dtype=torch.bool)
        self.text_available = torch.ones(num_samples, dtype=torch.bool)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return {
            "sample_id": f"sample_{idx}",
            "pixel_values": self.pixels[idx],
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
            "image_available": self.image_available[idx],
            "text_available": self.text_available[idx],
        }


def collate_multimodal(items):
    return MockMultimodalBatch(
        sample_ids=[x["sample_id"] for x in items],
        pixel_values=torch.stack([x["pixel_values"] for x in items]),
        input_ids=torch.stack([x["input_ids"] for x in items]),
        attention_mask=torch.stack([x["attention_mask"] for x in items]),
        labels=torch.stack([x["labels"] for x in items]),
        image_available=torch.stack([x["image_available"] for x in items]),
        text_available=torch.stack([x["text_available"] for x in items]),
    )


def make_loader(num_samples, num_classes, batch_size=8, multi_label=False, seed=0, shuffle=False):
    ds = SyntheticMultimodalDataset(
        num_samples=num_samples,
        num_classes=num_classes,
        multi_label=multi_label,
        seed=seed,
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_multimodal)


def test_losses_all_datasets():
    ce_food = build_loss("food101")
    assert isinstance(ce_food, nn.CrossEntropyLoss)
    loss_food = compute_loss(ce_food, torch.randn(4, 101, requires_grad=True), torch.tensor([0, 1, 50, 100]))
    assert torch.isfinite(loss_food) and loss_food.ndim == 0

    ce_hm = build_loss("hatememes")
    assert isinstance(ce_hm, nn.CrossEntropyLoss)
    loss_hm = compute_loss(ce_hm, torch.randn(4, 2, requires_grad=True), torch.tensor([0, 1, 1, 0]))
    assert torch.isfinite(loss_hm) and loss_hm.ndim == 0

    bce_hm = build_loss("hatememes", num_classes=1)
    assert isinstance(bce_hm, nn.BCEWithLogitsLoss)
    loss_hm1 = compute_loss(bce_hm, torch.randn(4, 1, requires_grad=True), torch.tensor([0, 1, 1, 0]))
    assert torch.isfinite(loss_hm1) and loss_hm1.ndim == 0

    bce_mm = build_loss("mmimdb")
    assert isinstance(bce_mm, nn.BCEWithLogitsLoss)
    loss_mm = compute_loss(
        bce_mm,
        torch.randn(4, 23, requires_grad=True),
        torch.randint(0, 2, (4, 23)),
    )
    assert torch.isfinite(loss_mm) and loss_mm.ndim == 0


def test_optimizer_trainable_only_and_frozen_guard():
    model = MockMoRAModel(num_classes=2)
    for name in ("adamw", "adam", "sgd"):
        opt = build_optimizer(model, name, learning_rate=1e-2, weight_decay=0.02)
        opt_param_ids = {id(p) for g in opt.param_groups for p in g["params"]}
        trainable_ids = {id(p) for p in model.get_trainable_parameters()}
        assert opt_param_ids == trainable_ids

    class LeakyModel(MockMoRAModel):
        def get_trainable_parameters(self):
            return self.parameters()

    with pytest.raises(ValueError, match="frozen parameter"):
        build_optimizer(LeakyModel(num_classes=2), "adamw", learning_rate=1e-2, weight_decay=0.01)


def test_scheduler_warmup_and_cosine_decay():
    model = MockMoRAModel(num_classes=2)
    opt = build_optimizer(model, "adamw", learning_rate=1e-2, weight_decay=0.01)
    sched = build_scheduler(opt, "cosine", num_training_steps=20, warmup_ratio=0.2)
    assert sched is not None

    lrs = []
    for _ in range(20):
        opt.step()
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])

    assert lrs[0] < lrs[3]
    assert lrs[3] == pytest.approx(1e-2, rel=1e-4)
    assert lrs[-1] < lrs[3]
    assert lrs[-1] == pytest.approx(0.0, abs=1e-6)
    assert build_scheduler(opt, "none", num_training_steps=10) is None


def test_backprop_updates_only_trainable_parameters(tmp_path: Path):
    model = MockMoRAModel(num_classes=2)
    frozen_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not param.requires_grad
    }
    trainable_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }

    loader = make_loader(num_samples=16, num_classes=2, batch_size=8, seed=1)
    config = TrainingConfig(
        epochs=1,
        learning_rate=1e-2,
        weight_decay=0.01,
        optimizer_name="adamw",
        scheduler_name="cosine",
        warmup_ratio=0.0,
        seed=42,
        checkpoint_dir=str(tmp_path / "ckpt"),
        early_stopping_patience=None,
        dataset_name="hatememes",
        device="cpu",
        use_amp=False,
    )
    Trainer().fit(model, loader, loader, config)

    for name, param in model.named_parameters():
        if not param.requires_grad:
            assert param.grad is None
            assert torch.equal(param.detach(), frozen_before[name])
        else:
            assert not torch.equal(param.detach(), trainable_before[name])


@pytest.mark.parametrize(
    ("dataset_name", "num_classes", "multi_label", "expected_metric"),
    [
        ("food101", 101, False, "accuracy"),
        ("hatememes", 2, False, "auroc"),
        ("mmimdb", 23, True, "f1_macro"),
    ],
)
def test_trainer_fit_all_three_datasets(tmp_path: Path, dataset_name, num_classes, multi_label, expected_metric):
    train_loader = make_loader(32, num_classes, batch_size=8, multi_label=multi_label, seed=10)
    val_loader = make_loader(24, num_classes, batch_size=8, multi_label=multi_label, seed=20)
    model = MockMoRAModel(num_classes=num_classes)
    ckpt_dir = tmp_path / dataset_name

    config = TrainingConfig(
        epochs=2,
        learning_rate=1e-2,
        weight_decay=0.02,
        optimizer_name="adamw",
        scheduler_name="cosine",
        warmup_ratio=0.1,
        seed=42,
        checkpoint_dir=str(ckpt_dir),
        early_stopping_patience=5,
        dataset_name=dataset_name,
        device="cpu",
        use_amp=False,
    )

    result = Trainer().fit(model, train_loader, val_loader, config)

    assert isinstance(result, TrainingResult)
    assert 0 <= result.best_epoch < 2
    assert 0.0 <= result.best_val_metric <= 1.0
    assert Path(result.checkpoint_path).exists()
    assert len(result.history) == 2
    assert expected_metric in result.history[0]["val_metrics"]

    assert (ckpt_dir / "history.json").exists()
    assert (ckpt_dir / "run_summary.json").exists()
    assert (ckpt_dir / "best_model_info.txt").exists()
    summary = json.loads((ckpt_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["primary_metric"] == expected_metric
    assert summary["parameter_counts"] == model.get_parameter_counts()
    assert "hardware" in summary and "total_time_sec" in summary


def test_trainer_config_works_with_exact_nine_interface_fields(tmp_path: Path):
    config = TrainingConfig(
        epochs=1,
        learning_rate=1e-3,
        weight_decay=0.01,
        optimizer_name="adamw",
        scheduler_name="cosine",
        warmup_ratio=0.1,
        seed=7,
        checkpoint_dir=str(tmp_path / "core9"),
        early_stopping_patience=None,
    )
    loader = make_loader(num_samples=16, num_classes=101, batch_size=8, seed=3)
    model = MockMoRAModel(num_classes=101)
    result = Trainer().fit(model, loader, loader, config)
    assert len(result.history) == 1
    assert Path(result.checkpoint_path).exists()


def test_early_stopping_triggers(tmp_path: Path):
    train_loader = make_loader(num_samples=16, num_classes=2, batch_size=8, seed=1)
    val_loader = make_loader(num_samples=16, num_classes=2, batch_size=8, seed=2)
    model = MockMoRAModel(num_classes=2)

    config = TrainingConfig(
        epochs=10,
        learning_rate=0.0,
        weight_decay=0.0,
        optimizer_name="adamw",
        scheduler_name="none",
        warmup_ratio=0.0,
        seed=42,
        checkpoint_dir=str(tmp_path / "es"),
        early_stopping_patience=2,
        dataset_name="hatememes",
        device="cpu",
        use_amp=False,
    )
    result = Trainer().fit(model, train_loader, val_loader, config)
    assert len(result.history) == 3
    assert result.best_epoch == 0


def test_checkpoint_save_and_load_preserves_state(tmp_path: Path):
    set_seed(123)
    model = MockMoRAModel(num_classes=5)
    batch = next(iter(make_loader(num_samples=8, num_classes=5, batch_size=8, seed=5)))

    model.eval()
    with torch.no_grad():
        expected_logits = model(batch).logits.clone()

    ckpt_path = save_checkpoint(
        model,
        tmp_path / "best_model.pt",
        epoch=3,
        best_val_metric=0.875,
        metrics={"accuracy": 0.875},
        trainable_only=True,
    )

    with torch.no_grad():
        for p in model.get_trainable_parameters():
            p.fill_(99.0)

    with torch.no_grad():
        corrupted_logits = model(batch).logits
    assert not torch.allclose(expected_logits, corrupted_logits)

    metadata = load_checkpoint(model, ckpt_path, map_location="cpu")
    assert metadata["epoch"] == 3
    assert metadata["best_val_metric"] == pytest.approx(0.875)

    model.eval()
    with torch.no_grad():
        restored_logits = model(batch).logits
    assert torch.equal(expected_logits, restored_logits)


def test_reproducibility_with_same_seed(tmp_path: Path):
    def run_once(run_dir: Path):
        set_seed(99)
        model = MockMoRAModel(num_classes=2)
        train_loader = make_loader(num_samples=16, num_classes=2, batch_size=8, seed=11)
        val_loader = make_loader(num_samples=16, num_classes=2, batch_size=8, seed=22)
        cfg = TrainingConfig(
            epochs=2,
            learning_rate=1e-2,
            weight_decay=0.01,
            optimizer_name="adamw",
            scheduler_name="cosine",
            warmup_ratio=0.1,
            seed=99,
            checkpoint_dir=str(run_dir),
            early_stopping_patience=None,
            dataset_name="hatememes",
            device="cpu",
            use_amp=False,
        )
        return Trainer().fit(model, train_loader, val_loader, cfg)

    r1 = run_once(tmp_path / "run1")
    r2 = run_once(tmp_path / "run2")

    assert r1.best_epoch == r2.best_epoch
    assert r1.best_val_metric == pytest.approx(r2.best_val_metric, abs=1e-7)
    for h1, h2 in zip(r1.history, r2.history):
        assert h1["train_loss"] == pytest.approx(h2["train_loss"], abs=1e-7)
        assert h1["val_loss"] == pytest.approx(h2["val_loss"], abs=1e-7)


def test_overfit_tiny_batch_and_section_9_integration_sequence(tmp_path: Path):
    set_seed(42)
    loader = make_loader(num_samples=12, num_classes=3, batch_size=6, seed=7)
    model = MockMoRAModel(num_classes=3, hidden_dim=32)

    train_cfg = TrainingConfig(
        epochs=25,
        learning_rate=5e-2,
        weight_decay=0.0,
        optimizer_name="adamw",
        scheduler_name="cosine",
        warmup_ratio=0.1,
        seed=42,
        checkpoint_dir=str(tmp_path / "overfit"),
        early_stopping_patience=None,
        dataset_name="custom_3class",
        num_classes=3,
        multi_label=False,
        val_metric="accuracy",
        eval_metrics=["accuracy", "f1_macro"],
        device="cpu",
        use_amp=False,
    )
    train_result = Trainer().fit(model, loader, loader, train_cfg)

    assert train_result.history[-1]["train_loss"] < train_result.history[0]["train_loss"] * 0.25
    assert train_result.best_val_metric >= 0.95

    load_checkpoint(model, train_result.checkpoint_path, map_location="cpu")
    eval_result = Evaluator().evaluate(
        model,
        loader,
        EvaluationConfig(
            dataset_name="custom_3class",
            metrics=["accuracy", "f1_macro"],
            num_classes=3,
            multi_label=False,
            return_predictions=True,
            device="cpu",
            use_amp=False,
        ),
    )
    assert eval_result.metrics["accuracy"] == pytest.approx(train_result.best_val_metric, abs=1e-6)
    assert eval_result.predictions is not None and eval_result.predictions.shape == (12, 3)


class SharedParams(nn.Module):
    def __init__(self, text_dim: int, vision_dim: int, rank: int = 2):
        super().__init__()
        self.text_basis = nn.Parameter(torch.randn(text_dim, rank) * 0.1)
        self.vision_basis = nn.Parameter(torch.randn(vision_dim, rank) * 0.1)


class SharedMoRAProjection(nn.Module):
    def __init__(self, linear: nn.Linear, shared_params: SharedParams, modality: str):
        super().__init__()
        self.linear = linear
        for p in self.linear.parameters():
            p.requires_grad_(False)
        self.shared_params = shared_params
        self.modality = modality
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, x):
        basis = (
            self.shared_params.vision_basis
            if self.modality == "vision"
            else self.shared_params.text_basis
        )
        delta = basis @ basis.T
        return F.linear(x, self.linear.weight + 0.01 * self.scale * delta, self.linear.bias)


class RepoStyleMoRAModel(nn.Module):
    #same format as src/models/model.py (dict batch with BatchFeature, dict output, shared params)

    def __init__(self, num_classes=101):
        super().__init__()
        shared = SharedParams(text_dim=8, vision_dim=3, rank=2)
        self.vision_q = SharedMoRAProjection(nn.Linear(3, 3), shared, "vision")
        self.vision_v = SharedMoRAProjection(nn.Linear(3, 3), shared, "vision")
        self.text_q = SharedMoRAProjection(nn.Linear(8, 8), shared, "text")
        self.text_v = SharedMoRAProjection(nn.Linear(8, 8), shared, "text")
        self.cls_head = nn.Linear(3 + 8, num_classes)

    def forward(self, batch):
        inputs = batch["inputs"]
        img_in = inputs.pixel_values.mean(dim=(2, 3))
        txt_in = inputs.input_ids.float()
        img_emb = self.vision_q(img_in) + self.vision_v(img_in)
        txt_emb = self.text_q(txt_in) + self.text_v(txt_in)
        logits = self.cls_head(torch.cat([img_emb, txt_emb], dim=1))
        return {"logits": logits}

    def get_trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]


def make_repo_style_loader(num_samples=16, num_classes=101, batch_size=8):
    gen = torch.Generator().manual_seed(42)
    batches = []
    for start in range(0, num_samples, batch_size):
        bs = min(batch_size, num_samples - start)
        inputs = BatchFeature(
            {
                "pixel_values": torch.randn(bs, 3, 4, 4, generator=gen),
                "input_ids": torch.randint(0, 50, (bs, 8), generator=gen),
                "attention_mask": torch.ones(bs, 8, dtype=torch.long),
            }
        )
        batches.append(
            {
                "inputs": inputs,
                "labels": torch.arange(start, start + bs) % num_classes,
                "missing_types": torch.zeros(bs, dtype=torch.long),
            }
        )
    return batches


def test_repo_model_dict_batchfeature_and_shared_checkpoint(tmp_path: Path):
    set_seed(42)
    train_loader = make_repo_style_loader(num_samples=16, num_classes=5, batch_size=8)
    val_loader = make_repo_style_loader(num_samples=8, num_classes=5, batch_size=8)
    model = RepoStyleMoRAModel(num_classes=5)

    moved = move_batch_to_device(train_loader[0], torch.device("cpu"))
    assert isinstance(moved["inputs"], BatchFeature)
    assert moved["inputs"].pixel_values.device == torch.device("cpu")

    cfg = TrainingConfig(
        epochs=2,
        learning_rate=1e-2,
        weight_decay=0.02,
        optimizer_name="adamw",
        scheduler_name="cosine",
        warmup_ratio=0.1,
        seed=42,
        checkpoint_dir=str(tmp_path / "repo_model"),
        early_stopping_patience=5,
        dataset_name="custom_5class",
        num_classes=5,
        multi_label=False,
        val_metric="accuracy",
        device="cpu",
        use_amp=False,
    )
    result = Trainer().fit(model, train_loader, val_loader, cfg)

    summary = json.loads((tmp_path / "repo_model" / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["parameter_counts"]["total"] > 0
    assert summary["parameter_counts"]["trainable"] > 0
    assert summary["parameter_counts"]["frozen"] > 0
    assert (
        summary["parameter_counts"]["trainable"] + summary["parameter_counts"]["frozen"]
        == summary["parameter_counts"]["total"]
    )

    load_checkpoint(model, result.checkpoint_path, map_location="cpu")
    model.eval()
    with torch.no_grad():
        expected_logits = model(val_loader[0])["logits"].clone()

    with torch.no_grad():
        for p in model.get_trainable_parameters():
            p.fill_(42.0)

    load_checkpoint(model, result.checkpoint_path, map_location="cpu")
    with torch.no_grad():
        restored_logits = model(val_loader[0])["logits"]
    assert torch.equal(expected_logits, restored_logits)
    assert model.vision_q.shared_params.text_basis is model.text_v.shared_params.text_basis

    eval_res = Evaluator().evaluate(
        model,
        val_loader,
        EvaluationConfig(
            dataset_name="custom_5class",
            metrics=["accuracy"],
            num_classes=5,
            multi_label=False,
            return_predictions=True,
            device="cpu",
            use_amp=False,
        ),
    )
    assert eval_res.metrics["accuracy"] == pytest.approx(result.best_val_metric, abs=1e-6)
    assert eval_res.predictions is not None and eval_res.predictions.shape == (8, 5)
