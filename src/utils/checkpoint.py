import dataclasses
import time
from pathlib import Path

import torch
from loguru import logger


def _serialize_config(config):
    if config is None:
        return None
    if dataclasses.is_dataclass(config) and not isinstance(config, type):
        return dataclasses.asdict(config)
    return config


def save_checkpoint(
    model,
    path,
    epoch,
    best_val_metric,
    metrics=None,
    config=None,
    optimizer=None,
    scheduler=None,
    trainable_only=True,
):
    #save weights and training info to disk
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    full_state = model.state_dict()
    trainable_names = {name for name, p in model.named_parameters() if p.requires_grad}

    #only save trainable weights so we dont copy the frozen CLIP backbone
    if trainable_only and trainable_names:
        weights = {name: t.detach().cpu() for name, t in full_state.items() if name in trainable_names}
        checkpoint_format = "trainable"
    else:
        weights = {name: t.detach().cpu() for name, t in full_state.items()}
        checkpoint_format = "full"

    payload = {
        "checkpoint_format": checkpoint_format,
        "epoch": epoch,
        "best_val_metric": float(best_val_metric),
        "metrics": dict(metrics) if metrics is not None else {},
        "config": _serialize_config(config),
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_state_dict": weights,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        payload["scheduler_state_dict"] = scheduler.state_dict()

    torch.save(payload, target)

    #save a short text summary next to the checkpoint
    info_path = target.with_name(f"{target.stem}_info.txt")
    with info_path.open("w", encoding="utf-8") as f:
        f.write(f"Epoch: {epoch + 1}\n")
        f.write(f"Best Val Metric: {best_val_metric:.6f}\n")
        f.write(f"Format: {checkpoint_format}\n")
        f.write(f"Num Saved Tensors: {len(weights)}\n")
        f.write(f"Saved At: {payload['saved_at']}\n")
        if metrics:
            for k, v in metrics.items():
                f.write(f"Metric[{k}]: {v:.6f}\n")

    logger.info(
        f"Saved checkpoint ({checkpoint_format}, {len(weights)} tensors) "
        f"to {target} (epoch {epoch + 1}, val={best_val_metric:.4f})"
    )
    return str(target)


def load_checkpoint(model, path, map_location=None, optimizer=None, scheduler=None):
    #load saved weights back into the model and return metadata
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError(f"Invalid checkpoint format at {ckpt_path}")

    state_dict = payload["model_state_dict"]
    checkpoint_format = payload.get("checkpoint_format", "full")

    if checkpoint_format == "trainable":
        result = model.load_state_dict(state_dict, strict=False)
        if result.unexpected_keys:
            raise RuntimeError(f"Unexpected keys in checkpoint: {result.unexpected_keys}")

        trainable_names = {name for name, p in model.named_parameters() if p.requires_grad}
        missing_trainable = trainable_names.intersection(result.missing_keys)
        if missing_trainable:
            raise RuntimeError(
                f"Missing trainable parameters in checkpoint: {sorted(missing_trainable)}"
            )
    else:
        model.load_state_dict(state_dict, strict=True)

    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in payload:
        scheduler.load_state_dict(payload["scheduler_state_dict"])

    metadata = {
        k: v
        for k, v in payload.items()
        if k not in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict")
    }
    logger.info(
        f"Loaded checkpoint ({checkpoint_format}) from {ckpt_path} "
        f"(epoch {metadata.get('epoch', -1) + 1}, val={metadata.get('best_val_metric', float('nan')):.4f})"
    )
    return metadata
