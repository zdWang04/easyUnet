from src.config import TrainConfig, ReasonConfig

from src.trainandval import train
from src.reasoning import reasoning

from pathlib import Path


train_cfg = TrainConfig(
    Path("./CamVid"),
    32,
    200,
    5e-3,
    0.9,
    1e-4,
    64,
    Path("./checkpoint"),
)

train(train_cfg)

reason_cfg = ReasonConfig(Path("./CamVid/test"), Path("./pred"))

reasoning(reason_cfg, train_cfg)
