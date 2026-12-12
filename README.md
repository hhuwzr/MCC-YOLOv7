# MCC-YOLOv7 简化结构实现

根据《面向电厂工业构筑物变形监测的合作立体标靶视觉检测方法》中文最终稿（2026-12-07）的网络设计编写，用于展示主要模块及其连接方式。

当前代码是独立 PyTorch 结构原型。主干借鉴 MobileNetV3 的倒残差与深度卷积设计，按论文描述加入 ECA、通道分割、拼接与混洗。各阶段层数、通道数和扩展比例为演示配置，完整实验网络仍需结合原始训练工程核对。

## 已实现

- 改进 Bneck，一半通道直连，另一半进行特征变换，拼接后混洗。
- ECA 通道注意力。
- P2/P3/P4 三尺度输出，步长分别为 4、8、16。
- CARAFE 内容感知上采样，使用归一化重组核聚合邻域特征。
- 自上而下、自下而上的多尺度融合和 CBAM。
- 每尺度三个 anchor 槽位的预测头，输出原始 logits。

## 运行

Python 3.9 或更高版本，在项目目录执行。

```bash
python -m pip install -r requirements.txt
python demo.py --size 128
python demo.py --size 160 --classes 2
```

演示输入为随机张量，检查各尺度尺寸和反向传播。CARAFE 的 unfold 实现便于理解，高分辨率训练时显存开销较大。

## 后续训练接入

模型输出格式为 `[batch, anchors, height, width, 5 + classes]`，末维依次预留框参数、objectness 和类别 logits。实际训练还需配置数据集、anchor 尺寸、目标分配、边框回归损失、分类损失及 objectness 损失，推理需添加框解码与 NMS。可结合 YOLOv7 原项目的数据管线和检测损失完成这些部分，接入时须检查输出接口并遵守其许可证。

本原型提供网络结构与梯度验证，尚未进行数据集训练、精度评估和速度评估。论文中的参数量、mAP 和 FPS 属于论文实验结果，本代码尚无对应复现实验结果。仓库提供的内容为源代码及使用说明。

## 参考

- [YOLOv7 官方工程](https://github.com/WongKinYiu/yolov7)
- [CARAFE 论文](https://arxiv.org/abs/1905.02188)
- [CBAM 论文](https://arxiv.org/abs/1807.06521)
- [ECA-Net 论文](https://arxiv.org/abs/1910.03151)
