
import torch
from PIL import Image

from src.models.clip import load_clip
from src.models.model import MoRAModel


def test_mora_model():

    # Load pretrained CLIP.
    clip_model, processor, device = load_clip()

    # Build the complete MoRA model.
    model = MoRAModel(
        clip_model=clip_model,
        num_classes=101,
        start_layer=10,
        rank=4,
        alpha=0.01,
        dropout=0.1,
    ).to(device)

    model.train()

    # Create dummy images.
    batch_size = 2

    dummy_images = [
        Image.new("RGB", (224, 224), color="red"),
        Image.new("RGB", (224, 224), color="blue"),
    ]

    # Process images and texts using CLIPProcessor.
    inputs = processor(
        text=[
            "a photo of a dog",
            "a photo of a cat",
        ],
        images=dummy_images,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
    )

    # Move all inputs to the selected device.
    inputs = inputs.to(device)

    # Create a batch in the expected DataLoader format.
    batch = {
        "inputs": inputs,
        "labels": torch.tensor([0, 1]).to(device),
        "missing_types": torch.tensor([0, 1]).to(device),
    }

    # Forward pass.
    output = model(batch)
    logits = output["logits"]

    assert logits.shape == (batch_size, 101), (
        f"Unexpected logits shape: {logits.shape}"
    )

    # Backward pass.
    loss = logits.mean()
    loss.backward()

    # Check trainable parameters.
    trainable_parameters = model.get_trainable_parameters()

    assert len(trainable_parameters) > 0

    for param in trainable_parameters:
        assert param.grad is not None, (
            "A trainable parameter did not receive a gradient."
        )

    # Verify that original CLIP parameters are frozen.
    mora_parameter_names = [
        "shared_params",
        "modality_A",
        "modality_B",
        "shared_magnitude",
        "specific_magnitude",
    ]

    for name, param in model.clip.named_parameters():

        if any(key in name for key in mora_parameter_names):
            continue

        assert not param.requires_grad, (
            f"Unexpected trainable CLIP parameter: {name}"
        )

    # Report results.
    print("Complete MoRA model test successful!")
    print("Device:", device)
    print("Logits:", logits.shape)
    print(
        "Trainable parameters:",
        sum(p.numel() for p in trainable_parameters),
    )


if __name__ == "__main__":
    test_mora_model()
