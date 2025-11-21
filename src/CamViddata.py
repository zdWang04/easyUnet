from PIL import Image
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2
from torch.utils.data import Dataset, DataLoader
import numpy as np

from pathlib import Path

from src.utils import getMaskClass, mask_to_class


class CamVidDataset(Dataset):
    def __init__(self, image_dir, label_dir, MASK_COLOR):
        super(CamVidDataset, self).__init__()

        self.MASK_COLOR = MASK_COLOR

        self.image_dir = image_dir
        self.label_dir = label_dir

        self.transform = A.Compose(
            [
                A.Resize(224, 224),
                A.HorizontalFlip(),
                A.VerticalFlip(),
                A.Normalize(),
                ToTensorV2(),
            ]
        )

        self.images = sorted(list(self.image_dir.iterdir()))
        self.labels = sorted(list(self.label_dir.iterdir()))

        assert len(self.images) == len(self.labels), (
            "amount of images must match labels'"
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.images[index]
        label_path = self.labels[index]

        image = np.array(Image.open(image_path).convert("RGB"))
        label = np.array(Image.open(label_path).convert("RGB"))
        mask = mask_to_class(label, self.MASK_COLOR)

        transformed = self.transform(image=image, mask=mask)
        return transformed["image"], transformed["mask"].long()


def get_dataloader(path: Path, batch_size=4, num_workers=4):
    dict_dir = path / "class_dict.csv"
    MASK_COLOR = getMaskClass(dict_dir)

    train_dir = path / "train"
    train_labels_dir = path / "train_labels"

    val_dir = path / "val"
    val_labels_dir = path / "val_labels"

    train_dataset = CamVidDataset(train_dir, train_labels_dir, MASK_COLOR)
    val_dataset = CamVidDataset(val_dir, val_labels_dir, MASK_COLOR)

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=batch_size,
        pin_memory=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        shuffle=True,
        batch_size=batch_size,
        pin_memory=True,
        num_workers=num_workers,
    )

    return train_loader, val_loader
