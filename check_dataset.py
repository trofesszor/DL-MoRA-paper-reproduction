import pyarrow as pa
import torch
from pathlib import Path

root = Path("datasets/hateful_memes")

for split in ["train", "val", "test"]:
    arrow_path = root / f"{split}.arrow"

    table = pa.ipc.RecordBatchFileReader(
        pa.memory_map(str(arrow_path), "r")
    ).read_all()

    mask_path = (
        root
        / "missing_tables"
        / f"hatememes_split{split}_missing_both_0.7.pt"
    )

    mask = torch.load(
        mask_path,
        map_location="cpu",
        weights_only=True,
    )

    print(f"\n{split.upper()}")
    print(f"Arrow rows: {table.num_rows}")
    print(f"Mask shape: {tuple(mask.shape)}")
    print(f"Mask entries: {mask.numel()}")
    print(f"Mask values: {torch.unique(mask).tolist()}")

    assert table.num_rows == mask.numel(), (
        f"Size mismatch in {split}: "
        f"{table.num_rows} vs {mask.numel()}"
    )

print("\nAll dataset splits and masks match!")
