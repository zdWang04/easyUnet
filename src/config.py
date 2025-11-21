from pathlib import Path


class TrainConfig:
    def __init__(
        self,
        data_root: Path,
        num_classes: int,
        epoches: int,
        lr: float,
        momentum: float,
        weight_decay: float,
        batch_size: int,
        checkpoint_path: Path,
    ):
        self.data_root = data_root
        self.num_classes = num_classes
        self.epoches = epoches
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.checkpoint_path = checkpoint_path


class ReasonConfig:
    def __init__(self, image_path: Path, save_path: Path):
        self.image_path = image_path
        self.save_path = save_path
