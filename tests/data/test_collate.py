
from functools import partial

from src.data.dataset import MissingDataset, collate_fn
from src.models.clip import load_clip


# Load dataset.
dataset = MissingDataset(
    data_dir="datasets/hateful_memes",
    dataset_name="hatememes",
    split="train",
    missing_type="both",
    missing_ratio=0.7,
)

# Load CLIP processor.
clip_model, processor, device = load_clip()

# Select a small batch.
samples = [
    dataset[i]
    for i in range(4)
]

# Process batch.
batch = collate_fn(samples, processor)

inputs = batch["inputs"]

print("Device:", device)
print("Pixel values:", inputs.pixel_values.shape)
print("Input IDs:", inputs.input_ids.shape)
print("Attention mask:", inputs.attention_mask.shape)
print("Labels:", batch["labels"].shape)
print("Missing types:", batch["missing_types"].shape)

assert inputs.pixel_values.shape == (4, 3, 224, 224)
assert inputs.input_ids.shape == (4, 77)
assert batch["labels"].shape == (4,)
assert batch["missing_types"].shape == (4,)

print("\nCollate test successful!")
