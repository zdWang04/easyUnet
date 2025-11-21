# easyUnet——一个 Unet 的简易实现

## [U-net](https://arxiv.org/abs/1505.04597)

U-net 是医疗图像处理中广泛使用的一种模型架构，此处对 U-net 进行了简单修改，并在 [CamVid](https://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/) 数据集上完成训练和测试。模型评估指标计算使用了[carpell](https://www.cnblogs.com/carpell/p/18909515)的实现

## 使用

```shell
pip3 install uv || pip install uv
git clone https://github.com/zdWang04/easyUnet.git && cd easyUnet
uv sync
uv run main.py
```
