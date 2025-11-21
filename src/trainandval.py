from src.config import TrainConfig
from src.model import UNet
from src.CamViddata import get_dataloader
from src.metric import SegmentationMetric

import numpy as np
import time
from tqdm import tqdm
from pathlib import Path

import torch
import torch.nn.modules as nn


def train(cfg: TrainConfig):
    if not cfg.checkpoint_path.exists():
        cfg.checkpoint_path.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # data
    train_locader, val_loader = get_dataloader(cfg.data_root, batch_size=cfg.batch_size)
    train_num, val_num = len(train_locader.dataset), len(val_loader.dataset)
    # model
    model = UNet(input_channels=3, num_classes=cfg.num_classes).to(device)

    # Loss
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        momentum=cfg.momentum,
    )
    schedule = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    scaler = torch.amp.GradScaler("cuda")

    history = {"train_loss": [], "val_loss": [], "pixel_accuracy": [], "miou": []}

    # to save the best performance epoch
    best_miou = 0.0

    # start train
    for epoch in range(cfg.epoches):
        model.train()
        train_loss = 0.0
        t0 = time.time()

        for image, mask in tqdm(
            train_locader, desc=f"{epoch + 1}/{cfg.epoches} [Train]"
        ):
            image = image.to(device)
            mask = mask.to(device)

            with torch.amp.autocast("cuda"):
                output = model(image)
                loss = criterion(output, mask)  #

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * image.size(0)

        train_loss /= train_num
        history["train_loss"].append(train_loss)

        # start validation
        model.eval()
        val_loss = 0.0
        evaluator = SegmentationMetric(cfg.num_classes)
        with torch.no_grad():
            for image, mask in tqdm(
                val_loader, desc=f"{epoch + 1}/{cfg.epoches} [ Val ]"
            ):
                image = image.to(device)
                mask = mask.to(device)

                output = model(image)
                loss = criterion(output, mask)
                val_loss += loss.item() * image.size(0)

                prediction = torch.argmax(output, dim=1)

                prediction = prediction.cpu().numpy()
                mask = mask.cpu().numpy()

                evaluator.addBatch(prediction, mask)

        val_loss /= val_num
        history["val_loss"].append(val_loss)

        scores = evaluator.get_scores()
        history["pixel_accuracy"].append(scores["Pixel Accuracy"])
        history["miou"].append(scores["Mean Intersection over Union(mIoU)"])

        for k, v in scores.items():
            if isinstance(v, np.ndarray):
                continue
            else:
                print(f"{k}:{v:.4f}")

        # save_best
        if scores["Mean Intersection over Union(mIoU)"] > best_miou:
            best_miou = scores["Mean Intersection over Union(mIoU)"]
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "schedule_state_dict": schedule.state_dict(),
                    "best_miou": best_miou,
                },
                cfg.checkpoint_path / Path("best_model.pth"),
            )
        schedule.step()
        print(f"[{epoch + 1}]\tTime: {time.time() - t0:2f} s")
    print("All done!")
