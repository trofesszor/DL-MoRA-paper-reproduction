
from functools import partial

import torch
from torch.utils.data import DataLoader

from src.data.dataset import MissingDataset, collate_fn


def build_dataloaders(
    data_dir,
    dataset_name,
    processor,
    batch_size=32,
    missing_type="both",
    missing_ratio=0.7,
    num_workers=0,
):
    """
    Builds train, validation and test DataLoaders.
    """

    dataloaders = {}

    for split in ["train", "val", "test"]:
        dataset = MissingDataset(
            data_dir=data_dir,
            dataset_name=dataset_name,
            split=split,
            missing_type=missing_type,
            missing_ratio=missing_ratio,
        )

        dataloaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=partial(
                collate_fn,
                processor=processor,
            ),
        )

    return dataloaders
