import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from loguru import logger
from torch.amp import GradScaler, autocast

from src.evaluation.evaluator import (
    EvaluationConfig,
    Evaluator,
    extract_labels,
    extract_logits,
    move_batch_to_device,
)
from src.evaluation.metrics import get_dataset_spec
from src.utils.checkpoint import save_checkpoint
from src.utils.logging import AverageMeter, get_hardware_info, save_json, setup_logger
from src.utils.seed import get_device, set_seed

from .losses import build_loss, compute_loss
from .optimizer import build_optimizer
from .scheduler import build_scheduler

import json


@dataclass
class TrainingConfig:
    epochs: int
    learning_rate: float
    weight_decay: float

    optimizer_name: str
    scheduler_name: str

    warmup_ratio: float

    seed: int

    checkpoint_dir: str

    early_stopping_patience: int | None

    #optional dataset and runtime settings
    dataset_name: str = "food101"
    num_classes: int | None = None
    multi_label: bool | None = None
    val_metric: str | None = None
    eval_metrics: list[str] | None = None
    eval_freq: int = 1
    device: str | None = None
    use_amp: bool = True
    betas: tuple[float, float] = (0.9, 0.98)
    eps: float = 1e-8
    gradient_accumulation_steps: int = 1
    grad_clip_norm: float | None = None
    log_interval: int = 100
    save_trainable_only: bool = True
    deterministic: bool = False


@dataclass
class TrainingResult:
    best_epoch: int
    best_val_metric: float

    checkpoint_path: str

    history: list[dict]


class EarlyStopping:
    #tracks best val score and tells us when to stop early

    def __init__(self, patience=None, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = -math.inf
        self.best_epoch = -1
        self.counter = 0   #epochs without improvement

    def step(self, score, epoch):
        #returns (improved, should_stop)
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            return True, False

        self.counter += 1
        should_stop = self.patience is not None and self.counter >= self.patience
        return False, should_stop


def count_parameters(model):
    #count total, trainable and frozen parameters
    if hasattr(model, "get_parameter_counts") and callable(model.get_parameter_counts):
        return model.get_parameter_counts()
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


class Trainer:
    #handles train/val loops and saves the best checkpoint

    def __init__(self, evaluator=None):
        self.evaluator = evaluator if evaluator is not None else Evaluator()

    def fit(self, model, train_loader, val_loader, config):
        #train the model and save the best checkpoint based on val metric
        if config.epochs <= 0:
            raise ValueError(f"epochs must be positive, got {config.epochs}.")
        if len(train_loader) == 0:
            raise ValueError("train_loader cannot be empty.")

        set_seed(config.seed, deterministic=config.deterministic)
        device = get_device(config.device)
        model.to(device)

        ckpt_dir = Path(config.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        log_sink_id = setup_logger(ckpt_dir, filename="train.log")

        run_start = time.perf_counter()
        try:
            spec = get_dataset_spec(config.dataset_name)
            if config.val_metric is not None:
                primary_metric = config.val_metric
            elif spec is not None:
                primary_metric = spec.primary_metric
            else:
                primary_metric = "accuracy"

            if config.eval_metrics is not None:
                eval_metrics = list(config.eval_metrics)
            elif spec is not None:
                eval_metrics = list(spec.default_metrics)
            else:
                eval_metrics = [primary_metric]

            if primary_metric not in eval_metrics:
                eval_metrics.insert(0, primary_metric)

            loss_fn = build_loss(
                config.dataset_name,
                multi_label=config.multi_label,
                num_classes=config.num_classes,
            )
            optimizer = build_optimizer(
                model=model,
                optimizer_name=config.optimizer_name,
                learning_rate=config.learning_rate,
                weight_decay=config.weight_decay,
                betas=config.betas,
                eps=config.eps,
            )
            accumulation_steps = config.gradient_accumulation_steps

            if accumulation_steps < 1:
                raise ValueError("gradient_accumulation_steps must be >= 1")

            total_steps = math.ceil(len(train_loader) / accumulation_steps) * config.epochs
            scheduler = build_scheduler(
                optimizer=optimizer,
                scheduler_name=config.scheduler_name,
                num_training_steps=total_steps,
                warmup_ratio=config.warmup_ratio,
            )

            amp_enabled = bool(config.use_amp and device.type == "cuda")
            scaler = GradScaler(device="cuda", enabled=amp_enabled)

            param_counts = count_parameters(model)
            hardware = get_hardware_info(device)
            logger.info(
                f"Starting training | dataset={config.dataset_name} | "
                f"epochs={config.epochs} | device={device} | amp={amp_enabled} | "
                f"val_metric={primary_metric} | seed={config.seed}"
            )
            logger.info(f"Parameters: {param_counts}")

            eval_config = EvaluationConfig(
                dataset_name=config.dataset_name,
                metrics=eval_metrics,
                num_classes=config.num_classes,
                multi_label=config.multi_label,
                return_predictions=False,
                device=str(device),
                use_amp=amp_enabled,
            )

            early_stopping = EarlyStopping(patience=config.early_stopping_patience)
            best_checkpoint_path = str(ckpt_dir / "best_model.pt")
            history = []

            for epoch in range(config.epochs):
                start = time.perf_counter()
                train_loss = self._train_one_epoch(
                    model=model,
                    loader=train_loader,
                    loss_fn=loss_fn,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    device=device,
                    amp_enabled=amp_enabled,
                    config=config,
                    epoch=epoch,
                )

                should_eval = (
                    (epoch + 1) % max(1, config.eval_freq) == 0
                    or (epoch == config.epochs - 1 and early_stopping.best_epoch == -1)
                )

                val_loss = None
                val_metrics = {}
                val_score = None
                should_stop = False

                if should_eval:
                    eval_result, val_loss = self.evaluator.evaluate_with_loss(
                        model=model,
                        dataloader=val_loader,
                        config=eval_config,
                        criterion=loss_fn,
                        loss_fn=compute_loss,
                    )
                    val_metrics = eval_result.metrics
                    val_score = float(val_metrics[primary_metric])

                    logger.info(
                        f"Epoch {epoch + 1:2d}/{config.epochs} | "
                        f"train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
                        f"val {primary_metric} {val_score:.4f} ({val_score * 100:.2f}%)"
                    )

                    improved, should_stop = early_stopping.step(val_score, epoch)
                    if improved:
                        best_checkpoint_path = save_checkpoint(
                            model=model,
                            path=ckpt_dir / "best_model.pt",
                            epoch=epoch,
                            best_val_metric=val_score,
                            metrics=val_metrics,
                            config=config,
                            trainable_only=config.save_trainable_only,
                        )
                else:
                    logger.info(f"Epoch {epoch + 1:2d}/{config.epochs} | train loss {train_loss:.4f}")

                epoch_time = time.perf_counter() - start
                current_lr = float(optimizer.param_groups[0]["lr"])
                history.append(
                    {
                        "epoch": epoch + 1,
                        "train_loss": float(train_loss),
                        "val_loss": float(val_loss) if val_loss is not None else None,
                        "val_metrics": dict(val_metrics),
                        "val_primary_metric": val_score,
                        "lr": current_lr,
                        "epoch_time_sec": round(epoch_time, 4),
                    }
                )

                # Save training history after every completed epoch.
                history_path = ckpt_dir / "history.json"

                with history_path.open("w", encoding="utf-8") as f:
                    json.dump(history, f, indent=4, ensure_ascii=False)

                # Save the latest model state for recovery.
                save_checkpoint(
                    model=model,
                    path=ckpt_dir / "last_checkpoint.pt",
                    epoch=epoch,
                    best_val_metric=early_stopping.best_score,
                    metrics=val_metrics or {},
                    config=config,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    trainable_only=config.save_trainable_only,
                )

                if should_stop:
                    logger.info(
                        f"Early stopping at epoch {epoch + 1} "
                        f"(best epoch {early_stopping.best_epoch + 1}, "
                        f"best {primary_metric}={early_stopping.best_score:.4f})"
                    )
                    break

            total_time = time.perf_counter() - run_start
            result = TrainingResult(
                best_epoch=early_stopping.best_epoch,
                best_val_metric=float(early_stopping.best_score),
                checkpoint_path=best_checkpoint_path,
                history=history,
            )

            save_json(history, ckpt_dir / "history.json")
            save_json(
                {
                    "config": config,
                    "parameter_counts": param_counts,
                    "hardware": hardware,
                    "primary_metric": primary_metric,
                    "best_epoch": early_stopping.best_epoch,
                    "best_val_metric": float(early_stopping.best_score),
                    "checkpoint_path": best_checkpoint_path,
                    "total_time_sec": round(total_time, 4),
                },
                ckpt_dir / "run_summary.json",
            )
            logger.info(
                f"Training finished in {total_time:.2f}s | "
                f"best epoch {early_stopping.best_epoch + 1} | "
                f"best {primary_metric}={early_stopping.best_score:.4f}"
            )
            return result
        finally:
            logger.remove(log_sink_id)

    def _train_one_epoch(
        self,
        model,
        loader,
        loss_fn,
        optimizer,
        scheduler,
        scaler,
        device,
        amp_enabled,
        config,
        epoch,
    ):
        # Run one training epoch with gradient accumulation.
        model.train()
        loss_meter = AverageMeter("train_loss")

        num_batches = len(loader)
        accumulation_steps = config.gradient_accumulation_steps

        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(loader, start=1):
            batch_on_device = move_batch_to_device(batch, device)
            labels = extract_labels(batch_on_device)

            # Determine the size of the current accumulation group.
            group_start = (
                ((step - 1) // accumulation_steps) * accumulation_steps
            )
            group_size = min(
                accumulation_steps,
                num_batches - group_start,
            )

            # Update weights after a complete group or the final batch.
            should_update = (
                step % accumulation_steps == 0
                or step == num_batches
            )

            with autocast(device_type="cuda", enabled=amp_enabled):
                output = model(batch_on_device)
                logits = extract_logits(output)
                loss = compute_loss(loss_fn, logits, labels)

            if not math.isfinite(loss.item()):
                raise FloatingPointError(
                    f"Training diverged: loss is {loss.item()} "
                    f"at epoch {epoch + 1}, step {step}."
                )

            # Average the gradients across the accumulation group.
            scaled_loss = loss / group_size

            if amp_enabled:
                scaler.scale(scaled_loss).backward()

                if should_update:
                    if config.grad_clip_norm is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            list(model.get_trainable_parameters()),
                            max_norm=config.grad_clip_norm,
                        )

                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()

                    optimizer_stepped = (
                        scaler.get_scale() >= scale_before
                    )
            else:
                scaled_loss.backward()

                if should_update:
                    if config.grad_clip_norm is not None:
                        torch.nn.utils.clip_grad_norm_(
                            list(model.get_trainable_parameters()),
                            max_norm=config.grad_clip_norm,
                        )

                    optimizer.step()
                    optimizer_stepped = True

            if should_update:
                if scheduler is not None and optimizer_stepped:
                    scheduler.step()

                optimizer.zero_grad(set_to_none=True)

            loss_meter.update(loss.item(), n=len(labels))

            if config.log_interval > 0 and step % config.log_interval == 0:
                lr = float(optimizer.param_groups[0]["lr"])
                logger.info(
                    f"Epoch {epoch + 1:2d}/{config.epochs} "
                    f"[{step}/{num_batches}] "
                    f"loss={loss_meter.val:.4f} "
                    f"(avg={loss_meter.avg:.4f}) lr={lr:.6g}"
                )

        return loss_meter.avg


