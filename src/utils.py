import pandas as pd
import numpy as np
from PIL import Image
import torchvision.transforms as T


def getMaskClass(class_dict_file):
    """
    从 class_dict_path 读取掩模类别和对应颜色
    """
    class_dict = pd.read_csv(class_dict_file)
    class_color = list(zip(class_dict["r"], class_dict["g"], class_dict["b"]))
    return class_color


def load_image(image_path, device):
    """
    推理时读取图片进行归一化和裁剪，但是不进行图像增强
    """
    image = Image.open(image_path).convert("RGB")
    transform = T.Compose(
        [
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    # [1,3,H,W]，unsqueeze 是为了匹配缺失的 batch 一项
    return transform(image).unsqueeze(0).to(device), image


def mask_to_color(mask, MASK_COLOR):
    """
    掩模 到 颜色
    """
    color_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    for label, color in enumerate(MASK_COLOR):
        color_mask[mask == label] = color
    return color_mask


def save_mask(mask, save_path, MASK_COLOR):
    """
    保存掩模预测结果
    """
    color_mask = mask_to_color(mask, MASK_COLOR)
    Image.fromarray(color_mask).save(save_path)


def mask_to_class(mask, MASK_COLOR):
    """
    根据 xxx_labels图片，将mask转换为对应类别
    """
    mask_class = np.zeros([mask.shape[0], mask.shape[1]])

    for index, color in enumerate(MASK_COLOR):
        color = np.array(color)
        matches = np.all(mask == color, axis=-1)
        mask_class[matches] = index
    return mask_class


# def overlay(raw_image, mask, alpha=0.6):
#     mask_color = mask_to_color(mask, MASK_COLOR)
#     pass
