
from src.data.builder import build_dataloaders
from src.models.clip import load_clip


_, processor, device = load_clip()

dataloaders = build_dataloaders(
    data_dir="datasets/hateful_memes",
    dataset_name="hatememes",
    processor=processor,
    batch_size=4,
    missing_type="both",
    missing_ratio=0.7,
    num_workers=0,
)

for split, loader in dataloaders.items():
    print(f"\n{split.upper()}")
    print("Dataset size:", len(loader.dataset))
    print("Number of batches:", len(loader))

    batch = next(iter(loader))

    print("Images:", batch["inputs"].pixel_values.shape)
    print("Texts:", batch["inputs"].input_ids.shape)
    print("Labels:", batch["labels"].shape)
    print("Missing types:", batch["missing_types"].shape)

print("\nDataLoader test successful!")
