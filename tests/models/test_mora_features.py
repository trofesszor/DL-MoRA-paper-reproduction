import torch

from src.models.clip import load_clip
from src.models.mora import inject_mora_layers


def test_mora_features():

    # Load pretrained CLIP.
    model, processor, device = load_clip()

    # Inject MoRA adapters.
    model = inject_mora_layers(
        clip_model=model,
        start_layer=10,
        rank=4,
        alpha=0.01,
        dropout=0.1,
    )

    model.eval()

    # Prepare two example texts.
    inputs = processor(
        text=[
            "a photo of a dog",
            "a photo of a cat",
        ],
        return_tensors="pt",
        padding="max_length",
        truncation=True,
    )

    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    # Generate dummy image inputs.
    pixel_values = torch.randn(
        2, 3, 224, 224
    ).to(device)

    # Extract image and text embeddings.
    image_output = model.vision_model(
        pixel_values=pixel_values
    )

    image_embeds = model.visual_projection(
        image_output.pooler_output
    )

    text_output = model.text_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    text_embeds = model.text_projection(
        text_output.pooler_output
    )

    assert image_embeds.shape == (2, 512)
    assert text_embeds.shape == (2, 512)

    # Check that gradients flow through the MoRA adapters.
    loss = (
        image_embeds.square().mean()
        + text_embeds.square().mean()
    )

    loss.backward()

    trainable_parameters = [
        param
        for param in model.parameters()
        if param.requires_grad
    ]

    assert len(trainable_parameters) > 0

    for param in trainable_parameters:
        assert param.grad is not None

    print("MoRA feature extraction test successful!")
    print("Image embeddings:", image_embeds.shape)
    print("Text embeddings:", text_embeds.shape)
    print(
        "Trainable parameters:",
        sum(p.numel() for p in trainable_parameters),
    )


if __name__ == "__main__":
    test_mora_features()