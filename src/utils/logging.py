import dataclasses
import json
import platform
from pathlib import Path

import torch
from loguru import logger


class AverageMeter:
    #keeps track of current value and running average

    def __init__(self, name="metric"):
        self.name = name
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        if self.count > 0:
            self.avg = self.sum / self.count

    def __str__(self):
        return f"{self.name}: {self.val:.4f} (avg: {self.avg:.4f})"


def setup_logger(log_dir, filename="train.log"):
    #save logs to a file inside log_dir
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    return logger.add(
        str(log_path / filename),
        level="INFO",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {message}",
    )


def _to_json_compatible(obj):
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _to_json_compatible(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.Tensor):
        return obj.item() if obj.ndim == 0 else obj.detach().cpu().tolist()
    if isinstance(obj, dict):
        return {str(k): _to_json_compatible(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_compatible(v) for v in obj]
    return obj


def save_json(data, path):
    #write data to a json file
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(_to_json_compatible(data), f, indent=2, ensure_ascii=False)
    return str(target)


def get_hardware_info(device):
    #get basic device and python/torch info for the run summary
    info = {
        "device": str(device),
        "device_type": device.type,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info["gpu_name"] = props.name
        info["gpu_total_memory_gb"] = round(props.total_memory / (1024**3), 2)
        info["cuda_version"] = torch.version.cuda
    return info
