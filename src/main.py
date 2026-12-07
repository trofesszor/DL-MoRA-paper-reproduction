from pathlib import Path

import hydra
from omegaconf import DictConfig
from transformers import CLIPProcessor

from src.data.builder import build_dataloaders
from src.models.clip import load_clip, MODEL_NAME
from src.models.model import MoRAModel
from src.training.trainer import Trainer, TrainingConfig
from src.utils.seed import set_seed

from src.evaluation.evaluator import EvaluationConfig, Evaluator
from src.evaluation.metrics import get_dataset_spec
from src.utils.checkpoint import load_checkpoint

import json
import torch


def check_data(cfg, processor):
    """Check all dataset splits without loading the CLIP model."""
    dataset_name = cfg.dataset.name

    dataloaders = build_dataloaders(
        data_dir=cfg.dataset.data_dir,
        dataset_name=dataset_name,
        processor=processor,
        batch_size=cfg.training.batch_size,
        missing_type=cfg.dataset.missing.type,
        missing_ratio=cfg.dataset.missing.ratio,
        num_workers=cfg.training.num_workers,
    )

    print(f"\nDataset: {dataset_name}")
    print(f"Data directory: {cfg.dataset.data_dir}")

    for split, dataloader in dataloaders.items():
        print(f"\n--- {split.upper()} ---")
        print(f"Samples: {len(dataloader.dataset)}")
        print(f"Batches: {len(dataloader)}")

        batch = next(iter(dataloader), None)

        if batch is None:
            raise ValueError(f"{split} dataset is empty!")

        inputs = batch["inputs"]

        print(f"Pixel values: {inputs.pixel_values.shape}")
        print(f"Input IDs: {inputs.input_ids.shape}")
        print(f"Labels: {batch['labels'].shape}")
        print(f"Label dtype: {batch['labels'].dtype}")
        print(f"Missing types: {batch['missing_types'].shape}")
        print(
            f"Missing type values: "
            f"{batch['missing_types'].unique().tolist()}"
        )

    print("\nData check successful!")


@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="config",
)
def main(cfg: DictConfig):
    set_seed(cfg.training.seed)

    dataset_name = cfg.dataset.name

    print(f"Dataset: {dataset_name}")
    print(f"Data directory: {cfg.dataset.data_dir}")

    # Data validation mode: load only the CLIP processor.
    if cfg.runtime.check_data:
        processor = CLIPProcessor.from_pretrained(MODEL_NAME)
        check_data(cfg, processor)
        return

    # Normal training mode.
    clip_model, processor, device = load_clip(
        device=cfg.runtime.device
    )

    dataloaders = build_dataloaders(
        data_dir=cfg.dataset.data_dir,
        dataset_name=dataset_name,
        processor=processor,
        batch_size=cfg.training.batch_size,
        missing_type=cfg.dataset.missing.type,
        missing_ratio=cfg.dataset.missing.ratio,
        num_workers=cfg.training.num_workers,
    )

    model = MoRAModel(
        clip_model=clip_model,
        num_classes=cfg.dataset.num_classes,
        start_layer=cfg.model.start_layer,
        rank=cfg.model.rank,
        alpha=cfg.model.alpha,
        dropout=cfg.model.dropout,
    )

    training_config = TrainingConfig(
        epochs=cfg.training.epochs,
        learning_rate=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        optimizer_name=cfg.training.optimizer_name,
        scheduler_name=cfg.training.scheduler_name,
        warmup_ratio=cfg.training.warmup_ratio,
        seed=cfg.training.seed,
        checkpoint_dir=str(Path("outputs") / dataset_name),
        early_stopping_patience=cfg.training.early_stopping_patience,
        dataset_name=dataset_name,
        num_classes=cfg.dataset.num_classes,
        multi_label=cfg.dataset.multi_label,
        val_metric=cfg.dataset.metric,
        device=str(device),
        use_amp=cfg.runtime.use_amp,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
    )

    trainer = Trainer()

    result = trainer.fit(
        model=model,
        train_loader=dataloaders["train"],
        val_loader=dataloaders["val"],
        config=training_config,
    )

    print("\nTraining completed!")
    print(f"Best epoch: {result.best_epoch + 1}")
    print(f"Best validation metric: {result.best_val_metric:.4f}")
    print(f"Checkpoint: {result.checkpoint_path}")

    # Load the best checkpoint before final testing.
    load_checkpoint(
        model=model,
        path=result.checkpoint_path,
        map_location=device,
    )
    
    # Select evaluation metrics based on the dataset type.
    dataset_spec = get_dataset_spec(dataset_name)

    if dataset_spec is None:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    eval_metrics = list(dataset_spec.default_metrics)

    # Add metrics common to all supported datasets.
    for metric in ("precision_macro", "recall_macro"):
        if metric not in eval_metrics:
            eval_metrics.append(metric)

    # Confusion matrix is only supported for single-label classification.
    if not cfg.dataset.multi_label:
        for metric in (
            "accuracy",
            "auroc",
            "f1_macro",
            "confusion_matrix",
        ):
            if metric not in eval_metrics:
                eval_metrics.append(metric)


    # Evaluate on the test split.
    test_config = EvaluationConfig(
        dataset_name=dataset_name,
        metrics=eval_metrics,
        num_classes=cfg.dataset.num_classes,
        multi_label=cfg.dataset.multi_label,
        device=str(device),
        use_amp=cfg.runtime.use_amp,
        return_predictions=True,
    )

    evaluator = Evaluator()

    test_result = evaluator.evaluate(
        model=model,
        dataloader=dataloaders["test"],
        config=test_config,
    )

    # Create output directory.
    output_dir = Path("outputs") / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save test metrics as JSON.
    results_path = output_dir / "test_results.json"

    results_payload = {
        "dataset": dataset_name,
        "seed": cfg.training.seed,
        "best_epoch": result.best_epoch + 1,
        "best_validation_metric": result.best_val_metric,
        "test_metrics": test_result.metrics,
    }

    with results_path.open("w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=4, ensure_ascii=False)

    # Save raw predictions and ground-truth labels.
    predictions_path = output_dir / "test_predictions.pt"

    torch.save(
        {
            "logits": test_result.predictions,
            "targets": test_result.targets,
        },
        predictions_path,
    )

    # Print final results.
    print("\nFinal test results:")

    for metric_name, metric_value in test_result.metrics.items():
        if isinstance(metric_value, list):
            print(f"{metric_name}:")
            for row in metric_value:
                print(f"  {row}")
        else:
            print(f"{metric_name}: {metric_value:.4f}")

    print(f"\nResults saved to: {results_path}")
    print(f"Predictions saved to: {predictions_path}")



if __name__ == "__main__":
    main()
