from torch import nn

from src.models.clip import load_clip
from src.models.mora import MoRALinear, inject_mora_layers


def test_mora_injection():

    # Load the pretrained CLIP model.
    model, processor, device = load_clip()

    # Inject MoRA into layers 10 and 11.
    model = inject_mora_layers(
        model,
        start_layer=10,
        rank=4,
        alpha=0.01,
        dropout=0.1,
    )

    vision_layers = model.vision_model.encoder.layers
    text_layers = model.text_model.encoder.layers

    # Check all target modules.
    for layer_idx in [10, 11]:

        for encoder_layers in [vision_layers, text_layers]:

            attention = encoder_layers[layer_idx].self_attn

            assert isinstance(attention.q_proj, MoRALinear)
            assert isinstance(attention.v_proj, MoRALinear)

    # Check that earlier layers remain unchanged.
    assert isinstance(
        vision_layers[9].self_attn.q_proj,
        nn.Linear,
    )

    assert isinstance(
        text_layers[9].self_attn.q_proj,
        nn.Linear,
    )

    # Check parameter sharing in layer 10.
    shared_10 = vision_layers[10].self_attn.q_proj.shared_params

    assert (
        shared_10
        is vision_layers[10].self_attn.v_proj.shared_params
    )

    assert (
        shared_10
        is text_layers[10].self_attn.q_proj.shared_params
    )

    assert (
        shared_10
        is text_layers[10].self_attn.v_proj.shared_params
    )

    # Check parameter sharing in layer 11.
    shared_11 = vision_layers[11].self_attn.q_proj.shared_params

    assert shared_10 is not shared_11

    # Check that original CLIP weights remain frozen.
    assert not vision_layers[10].self_attn.q_proj.linear.weight.requires_grad

    # Count trainable parameters.
    trainable_params = [
        (name, param)
        for name, param in model.named_parameters()
        if param.requires_grad
    ]

    trainable_count = sum(
        param.numel()
        for _, param in trainable_params
    )

    assert trainable_count > 0

    print("MoRA injection test successful!")
    print("Device:", device)
    print("Injected layers: 10, 11")
    print("Trainable parameter count:", trainable_count)


if __name__ == "__main__":
    test_mora_injection()