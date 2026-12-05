import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SharedMoRAParameters(nn.Module):
    """
    Parameters shared between the vision and text modalities.

    One instance is shared by the vision and text projections
    belonging to the same Transformer layer.
    """

    def __init__(
        self,
        text_dim: int,
        vision_dim: int,
        rank: int = 4,
    ):
        super().__init__()

        if rank <= 0:
            raise ValueError("rank must be positive")

        std = 1.0 / math.sqrt(rank)

        self.text_basis = nn.Parameter(
            torch.randn(text_dim, rank) * std
        )

        self.vision_basis = nn.Parameter(
            torch.randn(vision_dim, rank) * std
        )


class MoRALinear(nn.Module):
    """
    MoRA adaptation of a square nn.Linear layer.

    modality must be either "vision" or "text".
    """

    def __init__(
        self,
        linear: nn.Linear,
        shared_params: SharedMoRAParameters,
        modality: str,
        alpha: float = 0.01,
        rank: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        if modality not in {"vision", "text"}:
            raise ValueError(
                "modality must be 'vision' or 'text'"
            )

        if linear.in_features != linear.out_features:
            raise ValueError(
                "This implementation expects a square Linear layer"
            )

        self.linear = linear
        self.shared_params = shared_params
        self.modality = modality
        self.alpha = alpha

        self.dim = linear.in_features

        # Freeze the original pretrained Linear parameters.
        for param in self.linear.parameters():
            param.requires_grad = False

        # Modality-specific low-rank parameters.
        std = 1.0 / math.sqrt(rank)

        self.modality_A = nn.Parameter(
            torch.randn(
                self.dim,
                rank,
                device=linear.weight.device,
                dtype=linear.weight.dtype,
            ) * std
        )

        self.modality_B = nn.Parameter(
            torch.zeros(
                rank,
                self.dim,
                device=linear.weight.device,
                dtype=linear.weight.dtype,
            )
        )

        # Learnable magnitudes, initialized from the original weights.
        original_magnitude = self.linear.weight.norm(
            p=2,
            dim=0,
            keepdim=True,
        )

        self.shared_magnitude = nn.Parameter(
            original_magnitude.detach().clone()
        )

        self.specific_magnitude = nn.Parameter(
            original_magnitude.detach().clone()
        )

        self.dropout = nn.Dropout(dropout)

    def compute_shared_delta(self):
        """
        Compute cross-modal low-rank adaptation.

        Vision:
            B_v @ (A_t.T @ A_t) @ B_v.T

        Text:
            A_t @ (B_v.T @ B_v) @ A_t.T
        """

        text_basis = self.shared_params.text_basis
        vision_basis = self.shared_params.vision_basis

        if self.modality == "vision":
            gram = text_basis.T @ text_basis

            return vision_basis @ gram @ vision_basis.T

        gram = vision_basis.T @ vision_basis

        return text_basis @ gram @ text_basis.T

    def compute_specific_delta(self):
        """Compute modality-specific low-rank adaptation."""

        return self.modality_A @ self.modality_B

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x = self.dropout(x)

        original_weight = self.linear.weight

        shared_delta = self.compute_shared_delta()
        specific_delta = self.compute_specific_delta()

        # Shared directional component.
        shared_numerator = (
            original_weight + self.alpha * shared_delta.T
        )

        shared_denominator = shared_numerator.norm(
            p=2,
            dim=0,
            keepdim=True,
        ).clamp(min=1e-5)

        shared_direction = (
            shared_numerator / shared_denominator
        )

        # Modality-specific directional component.
        specific_numerator = (
            original_weight + self.alpha * specific_delta.T
        )

        specific_denominator = specific_numerator.norm(
            p=2,
            dim=0,
            keepdim=True,
        ).clamp(min=1e-5)

        specific_direction = (
            specific_numerator / specific_denominator
        )

        # Combine both adapted directions.
        adapted_weight = (
            self.shared_magnitude * shared_direction
            + self.specific_magnitude * specific_direction
        )

        return F.linear(
            x,
            adapted_weight,
            self.linear.bias,
        )

def inject_mora_layers(
    clip_model: nn.Module,
    start_layer: int = 10,
    rank: int = 4,
    alpha: float = 0.01,
    dropout: float = 0.1,
):
    """
    Inject MoRA adapters into the last CLIP Transformer layers.

    Target modules:
        Vision: q_proj, v_proj
        Text:   q_proj, v_proj

    One SharedMoRAParameters instance is created per Transformer layer.
    """

    # Freeze the original CLIP model.
    for param in clip_model.parameters():
        param.requires_grad = False

    vision_layers = clip_model.vision_model.encoder.layers
    text_layers = clip_model.text_model.encoder.layers

    if len(vision_layers) != len(text_layers):
        raise ValueError("Vision and text encoders have different depths.")

    if not 0 <= start_layer < len(vision_layers):
        raise ValueError("Invalid start_layer.")

    for layer_idx in range(start_layer, len(vision_layers)):

        vision_attention = vision_layers[layer_idx].self_attn
        text_attention = text_layers[layer_idx].self_attn

        # Obtain the original projection layers.
        vision_q = vision_attention.q_proj
        text_q = text_attention.q_proj

        # Create one shared parameter set for this Transformer layer.
        shared_params = SharedMoRAParameters(
            text_dim=text_q.in_features,
            vision_dim=vision_q.in_features,
            rank=rank,
        ).to(
            device=vision_q.weight.device,
            dtype=vision_q.weight.dtype,
        )

        # Replace Q and V projections in both modalities.
        for attention, modality in [
            (vision_attention, "vision"),
            (text_attention, "text"),
        ]:
            for projection_name in ["q_proj", "v_proj"]:

                original_linear = getattr(
                    attention,
                    projection_name,
                )

                mora_layer = MoRALinear(
                    linear=original_linear,
                    shared_params=shared_params,
                    modality=modality,
                    alpha=alpha,
                    rank=rank,
                    dropout=dropout,
                )

                setattr(
                    attention,
                    projection_name,
                    mora_layer,
                )

    return clip_model