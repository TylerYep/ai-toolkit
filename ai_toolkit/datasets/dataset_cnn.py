from __future__ import annotations

from typing import TYPE_CHECKING, Any, override

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms  # type: ignore[import-untyped]

from ai_toolkit.datasets.dataset import DatasetLoader, TensorDataLoader

if TYPE_CHECKING:
    from ai_toolkit.args import Arguments


class DatasetCNN(DatasetLoader):
    def __init__(self) -> None:
        super().__init__()
        self.CLASS_LABELS = [
            "T-shirt/top",
            "Trouser",
            "Pullover",
            "Dress",
            "Coat",
            "Sandal",
            "Shirt",
            "Sneaker",
            "Bag",
            "Ankle boot",
        ]

    @staticmethod
    def get_transforms(img_dim=None):
        del img_dim
        return transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
        )

    @override
    def load_train_data(
        self, args: Arguments, device: torch.device, val_split: float = 0.2
    ) -> tuple[TensorDataLoader, TensorDataLoader, tuple[Any, ...]]:
        orig_dataset = datasets.FashionMNIST(
            str(self.DATA_PATH),
            train=True,
            download=True,
            transform=self.get_transforms(),
        )
        train_loader, val_loader = self.split_data(
            orig_dataset, args, device, val_split
        )
        init_params = (torch.Size((1, 28, 28)),)
        return train_loader, val_loader, init_params

    @override
    def load_test_data(self, args: Arguments, device: torch.device) -> TensorDataLoader:
        collate_fn = self.get_collate_fn(device)
        test_set = datasets.FashionMNIST(
            str(self.DATA_PATH), train=False, transform=self.get_transforms()
        )
        return DataLoader(
            test_set,
            batch_size=args.test_batch_size,
            collate_fn=collate_fn,
            pin_memory=torch.cuda.is_available(),
            num_workers=args.num_workers,
        )
