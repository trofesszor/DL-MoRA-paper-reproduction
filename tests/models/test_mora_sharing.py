import torch.nn as nn

from src.models.mora import (
    SharedMoRAParameters,
    MoRALinear,
)


def create_layer(shared, dim, modality):
    return MoRALinear(
        linear=nn.Linear(dim, dim),
        shared_params=shared,
        modality=modality,
        rank=4,
    )


def test_parameter_sharing():

    # Layer 10: one shared parameter set.
    shared_10 = SharedMoRAParameters(512, 768, rank=4)

    vision_q_10 = create_layer(shared_10, 768, "vision")
    vision_v_10 = create_layer(shared_10, 768, "vision")

    text_q_10 = create_layer(shared_10, 512, "text")
    text_v_10 = create_layer(shared_10, 512, "text")

    # Layer 11: independent shared parameter set.
    shared_11 = SharedMoRAParameters(512, 768, rank=4)

    vision_q_11 = create_layer(shared_11, 768, "vision")

    # Q and V in the same layer share parameters.
    assert vision_q_10.shared_params is vision_v_10.shared_params
    assert text_q_10.shared_params is text_v_10.shared_params

    # Both modalities in the same layer share parameters.
    assert vision_q_10.shared_params is text_q_10.shared_params

    # Different Transformer layers must not share parameters.
    assert vision_q_10.shared_params is not vision_q_11.shared_params

    print("MoRA parameter sharing test successful!")


if __name__ == "__main__":
    test_parameter_sharing()
