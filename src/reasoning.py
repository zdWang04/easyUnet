import torch
from pathlib import Path
from tqdm import tqdm


from src.config import ReasonConfig, TrainConfig
from src.model import UNet
from src.utils import getMaskClass, load_image, save_mask


def reasoning(reason_cfg: ReasonConfig, train_cfg: TrainConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(
        train_cfg.checkpoint_path / "best_model.pth",
        weights_only=False,
        map_location=device,
    )
    model = UNet(3, train_cfg.num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    reason_cfg.save_path.mkdir(exist_ok=True)

    if reason_cfg.image_path.is_dir():
        # 多张预测
        image_list = list(reason_cfg.image_path.iterdir())
    else:
        # 单张预测
        image_list = [reason_cfg.image_path]

    MASK_COLOR = getMaskClass(train_cfg.data_root / "class_dict.csv")

    model.eval()

    for image in tqdm(image_list):
        image_tensor, image_raw = load_image(image, device)

        with torch.no_grad():
            output = model(image_tensor)
            pred = torch.argmax(output.squeeze(), 0).cpu().numpy()
        image_save_path = reason_cfg.save_path / Path(image.name)
        save_mask(pred, image_save_path, MASK_COLOR)
