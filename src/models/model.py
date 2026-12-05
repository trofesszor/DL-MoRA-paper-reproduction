
import torch.nn as nn

from src.models.mora import inject_mora_layers
from src.models.classifier import MultimodalClassifier


class MoRAModel(nn.Module):

    def __init__(
        self,
        clip_model: nn.Module,
        num_classes: int,
        start_layer: int = 10,
        rank: int = 4,
        alpha: float = 0.01,
        dropout: float = 0.1,
        embedding_dim: int = 512,
    ):
        super().__init__()

        # Inject MoRA adapters into the pretrained CLIP model.
        self.clip = inject_mora_layers(
            clip_model=clip_model,
            start_layer=start_layer,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
        )

        # Create the multimodal classification head.
        self.classifier = MultimodalClassifier(
            num_classes=num_classes,
            embedding_dim=embedding_dim,
        )

    def forward(self, batch):

        inputs = batch["inputs"]

        pixel_values = inputs.pixel_values
        input_ids = inputs.input_ids
        attention_mask = inputs.attention_mask

        # Extract image features.
        image_output = self.clip.vision_model(
            pixel_values=pixel_values,
            return_dict=True,
        )

        image_embeds = self.clip.visual_projection(
            image_output.pooler_output
        )

        # Extract text features.
        text_output = self.clip.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )

        text_embeds = self.clip.text_projection(
            text_output.pooler_output
        )

        # Concatenate both modalities and classify.
        logits = self.classifier(
            image_embeds,
            text_embeds,
        )

        return {
            "logits": logits,
        }

    def get_trainable_parameters(self):
        return [
            param
            for param in self.parameters()
            if param.requires_grad
        ]
