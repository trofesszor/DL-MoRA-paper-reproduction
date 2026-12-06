
from src.data.dataset import MissingDataset


dataset = MissingDataset(
    data_dir="datasets/hateful_memes",
    dataset_name="hatememes",
    split="train",
    missing_type="both",
    missing_ratio=0.7,
)

print("Dataset length:", len(dataset))

sample = dataset[0]

print("Image size:", sample["image"].size)
print("Text:", sample["text"])
print("Label:", sample["label"])
print("Missing type:", sample["missing_type"])

assert sample["image"].mode == "RGB"
assert sample["label"] in [0, 1]
assert sample["missing_type"] in [0, 1, 2]

print("\nDataset test successful!")
