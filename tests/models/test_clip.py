import torch
from PIL import Image

from src.models.clip import load_clip


# Load CLIP
model, processor, device = load_clip()

print("CLIP successfully loaded!")
print("Device:", device)

# Create a test image
image = Image.new("RGB", (224, 224), color="red")

# Test text
text = ["A red car", "A dog", "A pizza"]

# Preprocess image and text
inputs = processor(
    images=image,
    text=text,
    return_tensors="pt",
    padding=True
)

# Move inputs to the model's device
inputs = {
    key: value.to(device)
    for key, value in inputs.items()
}

# Run CLIP
with torch.no_grad():
    outputs = model(**inputs)

print("Image embedding shape:", outputs.image_embeds.shape)
print("Text embedding shape:", outputs.text_embeds.shape)
print("CLIP test successful!")
