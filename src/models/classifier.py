import torch
import torch.nn as nn


class MultimodalClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        embedding_dim: int = 512,
    ):
        super().__init__()

        self.cls_head = nn.Linear(
            embedding_dim * 2,
            num_classes,
        )

    def forward(
        self,
        image_embeds: torch.Tensor,
        text_embeds: torch.Tensor,
    ) -> torch.Tensor:

        # Concatenate image and text embeddings.
        combined_features = torch.cat(
            [image_embeds, text_embeds],
            dim=1,
        )

        # Predict class logits.
        logits = self.cls_head(combined_features)

        return logits
