import torch
import torch.nn as nn

from src.models.mora import (
    SharedMoRAParameters,
    MoRALinear,
)


def test_mora():

    # Create shared parameters for CLIP ViT-B/16 dimensions.
    shared = SharedMoRAParameters(
        text_dim=512,
        vision_dim=768,
        rank=4,
    )

    # Create original frozen Linear layers.
    vision_linear = nn.Linear(768, 768)
    text_linear = nn.Linear(512, 512)

    # Wrap both layers with MoRA.
    vision_mora = MoRALinear(
        linear=vision_linear,
        shared_params=shared,
        modality="vision",
        rank=4,
    )

    text_mora = MoRALinear(
        linear=text_linear,
        shared_params=shared,
        modality="text",
        rank=4,
    )

    # Create dummy inputs.
    vision_input = torch.randn(2, 10, 768)
    text_input = torch.randn(2, 10, 512)

    # Forward pass.
    vision_output = vision_mora(vision_input)
    text_output = text_mora(text_input)

    # Check output dimensions.
    assert vision_output.shape == (2, 10, 768)
    assert text_output.shape == (2, 10, 512)

    # Check numerical stability.
    assert torch.isfinite(vision_output).all()
    assert torch.isfinite(text_output).all()

    # Backward pass.
    loss = (
        vision_output.square().mean()
        + text_output.square().mean()
    )

    loss.backward()

    # Original Linear weights must remain frozen.
    assert not vision_mora.linear.weight.requires_grad
    assert not text_mora.linear.weight.requires_grad

    # MoRA parameters must receive gradients.
    assert vision_mora.modality_A.grad is not None
    assert vision_mora.modality_B.grad is not None
    assert text_mora.modality_A.grad is not None
    assert text_mora.modality_B.grad is not None

    assert shared.text_basis.grad is not None
    assert shared.vision_basis.grad is not None

    print("MoRA test successful!")
    print("Vision output:", vision_output.shape)
    print("Text output:", text_output.shape)


if __name__ == "__main__":
    test_mora()
