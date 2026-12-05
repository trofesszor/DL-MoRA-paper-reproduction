import torch


def build_optimizer(
    model,
    optimizer_name,
    learning_rate,
    weight_decay,
    betas=(0.9, 0.98),
    eps=1e-8,
    momentum=0.9,
):
    #build optimizer for trainable params only (keep frozen CLIP weights unchanged)
    if not hasattr(model, "get_trainable_parameters"):
        raise TypeError("Model must implement get_trainable_parameters().")

    trainable_params = list(model.get_trainable_parameters())
    if not trainable_params:
        raise ValueError("Model returned no trainable parameters.")

    frozen_params = [p for p in trainable_params if not p.requires_grad]
    if frozen_params:
        raise ValueError(
            f"get_trainable_parameters() included {len(frozen_params)} frozen parameter(s)."
        )

    name = optimizer_name.strip().lower()
    if name == "adamw":
        return torch.optim.AdamW(
            trainable_params,
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
        )
    if name == "adam":
        return torch.optim.Adam(
            trainable_params,
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
        )
    if name == "sgd":
        return torch.optim.SGD(
            trainable_params,
            lr=learning_rate,
            weight_decay=weight_decay,
            momentum=momentum,
        )

    raise ValueError(f"Unsupported optimizer '{optimizer_name}'. Supported: adamw, adam, sgd.")
