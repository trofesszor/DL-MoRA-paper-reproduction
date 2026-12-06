
import io
from pathlib import Path

import pyarrow as pa
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_pil_image


DATASET_CONFIG = {
    "hatememes": {
        "text_column": "text",
        "multi_label": False,
    },
    "food101": {
        "text_column": "text",
        "multi_label": False,
    },
    "mmimdb": {
        "text_column": "plots",
        "multi_label": True,
    },
}


class MissingDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        dataset_name: str,
        split: str,
        missing_type: str = "both",
        missing_ratio: float = 0.7,
    ):
        self.data_dir = Path(data_dir)
        self.dataset_name = dataset_name.lower()
        self.split = split

        if self.dataset_name not in DATASET_CONFIG:
            raise ValueError(
                f"Unsupported dataset: {self.dataset_name}"
            )

        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported split: {split}")

        if missing_type not in {"both", "image", "text"}:
            raise ValueError(
                f"Unsupported missing type: {missing_type}"
            )

        if not 0.0 <= missing_ratio <= 0.9:
            raise ValueError("Invalid missing ratio.")

        config = DATASET_CONFIG[self.dataset_name]
        self.multi_label = config["multi_label"]

        # Load Arrow file.
        arrow_path = self.data_dir / f"{split}.arrow"

        with pa.memory_map(str(arrow_path), "r") as source:
            table = pa.ipc.RecordBatchFileReader(source).read_all()

        self.images = table["image"]
        self.texts = table[config["text_column"]]
        self.labels = table["label"]

        assert (
            len(self.images) == len(self.texts) == len(self.labels)
        )

        # Map each text description to its corresponding image.
        self.index_mapping = []

        for image_index in range(len(self.images)):
            texts = self.texts[image_index].as_py()

            for text_index in range(len(texts)):
                self.index_mapping.append(
                    (image_index, text_index)
                )

        # Load the official pre-generated missing-modality mask.
        mask_filename = (
            f"{self.dataset_name}_split{split}_missing_"
            f"{missing_type}_{missing_ratio}.pt"
        )

        mask_path = self.data_dir / "missing_tables" / mask_filename

        if not mask_path.exists():
            raise FileNotFoundError(
                f"Missing-modality mask not found: {mask_path}"
            )

        self.missing_table = torch.load(
            mask_path,
            map_location="cpu",
            weights_only=True,
        )

        if len(self.missing_table) != len(self.images):
            raise ValueError(
                "Missing mask size does not match dataset size."
            )

    def __len__(self):
        return len(self.index_mapping)

    def __getitem__(self, index):
        image_index, text_index = self.index_mapping[index]

        image_bytes = self.images[image_index].as_py()
        text_list = self.texts[image_index].as_py()
        text = text_list[text_index]

        label = self.labels[image_index].as_py()

        missing_type = int(
            self.missing_table[image_index].item()
        )

        # Decode image.
        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        # Replace missing modalities.
        if missing_type == 2:
            image = to_pil_image(
                torch.ones(image.size)
            ).convert("RGB")

        if missing_type == 1:
            text = ""

        return {
            "image": image,
            "text": text,
            "label": label,
            "missing_type": missing_type,
        }

def collate_fn(batch, processor):
    """
    Converts a list of dataset samples into a model-ready batch.
    """

    images = [sample["image"] for sample in batch]
    texts = [sample["text"] for sample in batch]
    labels = [sample["label"] for sample in batch]
    missing_types = [
        sample["missing_type"] for sample in batch
    ]

    # Process images and texts using CLIPProcessor.
    inputs = processor(
        text=texts,
        images=images,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=77,
    )

    # Convert labels to PyTorch tensors.
    labels = torch.tensor(labels)

    if labels.dim() == 2:
        labels = labels.float()

    # Convert missing modality indicators.
    missing_types = torch.tensor(
        missing_types,
        dtype=torch.long,
    )

    # Preserve the CLIP EOS token in the second-to-last position,
    # matching the original MoRA implementation.
    eos_token_id = processor.tokenizer.eos_token_id
    pad_token_id = processor.tokenizer.pad_token_id

    for input_id in inputs.input_ids:
        if input_id[-2].item() != eos_token_id:
            input_id[-2] = pad_token_id

    return {
        "inputs": inputs,
        "labels": labels,
        "missing_types": missing_types,
    }
