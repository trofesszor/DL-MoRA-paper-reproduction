import torch
from transformers import CLIPModel, CLIPProcessor


MODEL_NAME = "openai/clip-vit-base-patch16"


def load_clip(device=None):
    ## Loads the pretrained CLIP model and its processor.

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load pretrained CLIP weights
    model = CLIPModel.from_pretrained(MODEL_NAME)

    # Load image preprocessing and text tokenizer
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)

    # Freeze all original CLIP parameters
    for param in model.parameters():
        param.requires_grad = False

    model = model.to(device)

    return model, processor, device
