import torch
from PIL import Image

from src.models.clip import load_clip


def main():
    # Load the original, unmodified CLIP model.
    model, processor, device = load_clip()
    model.eval()

    # Create deterministic test inputs.
    image = Image.new("RGB", (224, 224), color=(120, 80, 160))
    texts = [
        "a photo of a cat",
        "a photo of a dog",
        "a photo of a car",
    ]

    inputs = processor(
        images=[image] * len(texts),
        text=texts,
        return_tensors="pt",
        padding=True,
    ).to(device)

    with torch.inference_mode():

        # 1. Manual image feature extraction.
        image_outputs = model.vision_model(
            pixel_values=inputs.pixel_values
        )
        manual_image_features = model.visual_projection(
            image_outputs.pooler_output
        )

        # 2. Reference image feature extraction.
        reference_image_output = model.get_image_features(
            pixel_values=inputs.pixel_values
        )

        reference_image_features = (
            reference_image_output.pooler_output
            if hasattr(reference_image_output, "pooler_output")
            else reference_image_output
        )

        # 3. Manual text feature extraction.
        text_outputs = model.text_model(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
        )
        manual_text_features = model.text_projection(
            text_outputs.pooler_output
        )

        # 4. Reference text feature extraction.
        reference_text_output = model.get_text_features(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
        )

        reference_text_features = (
            reference_text_output.pooler_output
            if hasattr(reference_text_output, "pooler_output")
            else reference_text_output
        )

    # Check dimensions.
    assert manual_image_features.shape == (3, 512)
    assert manual_text_features.shape == (3, 512)

    assert reference_image_features.shape == (3, 512)
    assert reference_text_features.shape == (3, 512)

    # Calculate maximum absolute differences.
    image_diff = (
        manual_image_features - reference_image_features
    ).abs().max().item()

    text_diff = (
        manual_text_features - reference_text_features
    ).abs().max().item()

    print(f"Device: {device}")
    print(f"Manual image shape: {manual_image_features.shape}")
    print(f"Reference image shape: {reference_image_features.shape}")
    print(f"Image maximum difference: {image_diff:.10f}")

    print(f"Manual text shape: {manual_text_features.shape}")
    print(f"Reference text shape: {reference_text_features.shape}")
    print(f"Text maximum difference: {text_diff:.10f}")

    # Check numerical equivalence.
    torch.testing.assert_close(
        manual_image_features,
        reference_image_features,
        rtol=1e-5,
        atol=1e-6,
    )

    torch.testing.assert_close(
        manual_text_features,
        reference_text_features,
        rtol=1e-5,
        atol=1e-6,
    )

    print("\nCLIP feature extraction validation successful!")


if __name__ == "__main__":
    main()
