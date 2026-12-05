
from src.models.clip import load_clip

model, processor, device = load_clip()

print("Vision encoder layers:")
print(len(model.vision_model.encoder.layers))

print("\nText encoder layers:")
print(len(model.text_model.encoder.layers))

print("\nVision attention module:")
print(model.vision_model.encoder.layers[-1].self_attn)

print("\nText attention module:")
print(model.text_model.encoder.layers[-1].self_attn)
