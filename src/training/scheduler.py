from transformers import (
    get_constant_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)


def build_scheduler(optimizer, scheduler_name, num_training_steps, warmup_ratio=0.1):
    #build lr scheduler with warmup (stepped every batch)
    if scheduler_name is None:
        return None

    name = scheduler_name.strip().lower()
    if name in ("none", "null", ""):
        return None

    if num_training_steps <= 0:
        raise ValueError(f"num_training_steps must be positive, got {num_training_steps}.")
    if not (0.0 <= warmup_ratio <= 1.0):
        raise ValueError(f"warmup_ratio must be in [0.0, 1.0], got {warmup_ratio}.")

    num_warmup_steps = int(num_training_steps * warmup_ratio)

    if name in ("cosine", "cosine_warmup", "cosine_with_warmup"):
        return get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )
    if name in ("linear", "linear_warmup", "linear_with_warmup"):
        return get_linear_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )
    if name in ("constant", "constant_warmup", "constant_with_warmup"):
        return get_constant_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=num_warmup_steps,
        )

    raise ValueError(
        f"Unsupported scheduler '{scheduler_name}'. Supported: cosine, linear, constant, none."
    )
