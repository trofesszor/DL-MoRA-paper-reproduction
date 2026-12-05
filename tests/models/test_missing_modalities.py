import torch
from PIL import Image

from src.models.clip import load_clip
from src.models.model import MoRAModel


def main():
    model, processor, device = load_clip()

    num_classes = 101

    mora_model = MoRAModel(
        clip_model=model,
        num_classes=num_classes,
        start_layer=10,
        rank=4,
        alpha=0.01,
        dropout=0.1,
    ).to(device)

    mora_model.eval()

    batch_size = 3

    # Original image and text.
    original_image = Image.new(
        "RGB", (224, 224), color=(120, 80, 160)
    )
    original_text = "A photo of a cat."

    # Reference missing-modality replacements.
    missing_image = Image.new(
        "RGB", (224, 224), color=(255, 255, 255)
    )
    missing_text = ""

    # Three scenarios in one batch.
    images = [
        original_image,  # Both modalities available.
        original_image,  # Missing text.
        missing_image,   # Missing image.
    ]

    texts = [
        original_text,   # Both modalities available.
        missing_text,    # Missing text.
        original_text,   # Missing image.
    ]

    inputs = processor(
        images=images,
        text=texts,
        return_tensors="pt",
        padding=True,
    ).to(device)

    batch = {
        "inputs": inputs,
        "labels": torch.tensor([0, 1, 2], device=device),
        "missing_types": torch.tensor([0, 1, 2], device=device),
    }

    # Validate input tensors.
    assert inputs.pixel_values.shape == (batch_size, 3, 224, 224)
    assert inputs.input_ids.shape[0] == batch_size
    assert inputs.attention_mask.shape == inputs.input_ids.shape

    assert torch.isfinite(inputs.pixel_values).all()
    assert torch.isfinite(inputs.input_ids.float()).all()

    # Run model.
    with torch.inference_mode():
        output = mora_model(batch)

    logits = output["logits"]

    # Validate output.
    assert logits.shape == (batch_size, num_classes)
    assert torch.isfinite(logits).all()

    print("Missing modality test successful!")
    print(f"Device: {device}")
    print(f"Pixel values shape: {inputs.pixel_values.shape}")
    print(f"Input IDs shape: {inputs.input_ids.shape}")
    print(f"Attention mask shape: {inputs.attention_mask.shape}")
    print(f"Logits shape: {logits.shape}")

    print("\nAll three scenarios passed:")
    print("1. Both modalities available")
    print("2. Missing text")
    print("3. Missing image")


if __name__ == "__main__":
    main()
