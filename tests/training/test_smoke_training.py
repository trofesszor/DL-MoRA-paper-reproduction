import torch

from src.data.builder import build_dataloaders
from src.models.clip import load_clip
from src.models.model import MoRAModel
from src.training.losses import build_loss, compute_loss
from src.training.optimizer import build_optimizer
from src.evaluation.evaluator import (
    extract_labels,
    extract_logits,
    move_batch_to_device,
)


def main():
    dataset_name = "hatememes"
    device = torch.device("cpu")

    print("Loading CLIP...")
    clip_model, processor, _ = load_clip(device=str(device))

    print("Loading one training batch...")
    dataloaders = build_dataloaders(
        data_dir="datasets/hateful_memes",
        dataset_name=dataset_name,
        processor=processor,
        batch_size=2,
        missing_type="both",
        missing_ratio=0.7,
        num_workers=0,
    )

    batch = next(iter(dataloaders["train"]))
    batch = move_batch_to_device(batch, device)

    print("Initializing MoRA model...")
    model = MoRAModel(
        clip_model=clip_model,
        num_classes=2,
        start_layer=10,
        rank=4,
        alpha=0.01,
        dropout=0.1,
    )

    model.to(device)
    model.train()

    # Build loss and optimizer
    loss_fn = build_loss(
        dataset_name,
        multi_label=False,
        num_classes=2,
    )

    optimizer = build_optimizer(
        model=model,
        optimizer_name="adamw",
        learning_rate=1e-4,
        weight_decay=0.01,
    )

    # Verify that frozen parameters are excluded from optimizer
    optimizer_params = {
        id(param)
        for group in optimizer.param_groups
        for param in group["params"]
    }

    frozen_params = [
        param for param in model.parameters()
        if not param.requires_grad
    ]

    assert all(
        id(param) not in optimizer_params
        for param in frozen_params
    )

    frozen_before = frozen_params[0].detach().clone()

    # Forward pass
    print("Running forward pass...")
    optimizer.zero_grad(set_to_none=True)

    output = model(batch)
    logits = extract_logits(output)
    labels = extract_labels(batch)

    loss = compute_loss(loss_fn, logits, labels)

    print("Logits shape:", logits.shape)
    print("Labels shape:", labels.shape)
    print("Loss:", loss.item())

    assert logits.shape == (2, 2)
    assert torch.isfinite(loss)

    # Backward pass
    print("Running backward pass...")
    loss.backward()

    trainable_params = model.get_trainable_parameters()

    params_with_grad = [
        param for param in trainable_params
        if param.grad is not None
    ]

    assert len(params_with_grad) > 0

    print(
        f"Parameters with gradients: "
        f"{len(params_with_grad)}/{len(trainable_params)}"
    )

    # Optimizer update
    trainable_before = [
        param.detach().clone()
        for param in trainable_params
    ]

    optimizer.step()

    changed_params = sum(
        not torch.equal(before, after.detach())
        for before, after in zip(trainable_before, trainable_params)
    )

    assert changed_params > 0
    assert torch.equal(frozen_before, frozen_params[0].detach())

    print("Changed trainable parameters:", changed_params)
    print("Frozen CLIP parameters unchanged:", True)
    print("\nMini training test successful!")


if __name__ == "__main__":
    main()
